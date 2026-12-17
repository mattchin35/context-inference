# Fit criterion evidence on the shared rows of each split.

.heldout_fit_file <- NULL
.heldout_fit_frame <- NULL
for (.heldout_fit_frame in rev(sys.frames())) {
  if (!is.null(.heldout_fit_frame$ofile)) {
    .heldout_fit_file <- .heldout_fit_frame$ofile
    break
  }
}
.heldout_fit_dir <- dirname(normalizePath(.heldout_fit_file, mustWork = TRUE))
source(file.path(.heldout_fit_dir, "context_switch_heldout_blocks.R"), local = TRUE)
source(file.path(.heldout_fit_dir, "tts_criterion.R"), local = TRUE)
source(file.path(.heldout_fit_dir, "tts_session_classification.R"), local = TRUE)
rm(.heldout_fit_file, .heldout_fit_frame, .heldout_fit_dir)

# Inputs: one complete split from assign_heldout_blocks(), the session's frozen
# eligible block data.frame in any order (tts in choices, nrew in preceding
# rewarded trials), and the nonnegative integer-valued session seed.
# Returns list(label, inner_folds, evidence). The primary label is derived
# from the rule-independent evidence. Inner folds keep original block keys
# and integer tuning folds of attempted fits, including failures.
fit_split_label <- function(assignment, blocks, seed) {
  assignment <- validate_heldout_fit_inputs(assignment, blocks, seed, full_session = FALSE)
  fitted <- fit_validated_heldout_split(assignment, blocks, as.integer(seed))
  list(label = evaluate_tts_rules(fitted$evidence, tts_expanded_session_rules()[1L, ]),
       inner_folds = fitted$inner_folds, evidence = fitted$evidence)
}

# Inputs: all sixteen assignments for one session, eligible blocks, and
# session seed as in fit_split_label(). Returns the same three data.frames,
# stacked in design/fold order, with the same seed for each split.
fit_heldout_session_labels <- function(assignments, blocks, seed) {
  assignments <- validate_heldout_fit_inputs(assignments, blocks, seed, full_session = TRUE)
  keys <- unique(assignments[c("design", "fold")])
  results <- lapply(seq_len(nrow(keys)), function(index) {
    selected <- assignments$design == keys$design[index] & assignments$fold == keys$fold[index]
    fit_validated_heldout_split(assignments[selected, ], blocks, as.integer(seed))
  })
  evidence <- do.call(rbind, lapply(results, "[[", "evidence"))
  inner_folds <- do.call(rbind, lapply(results, "[[", "inner_folds"))
  rownames(evidence) <- rownames(inner_folds) <- NULL
  list(label = evaluate_tts_rules(evidence, tts_expanded_session_rules()[1L, ]),
       inner_folds = inner_folds, evidence = evidence)
}

# Inputs: one validated split in original block order, frozen eligible TTS
# rows and session seed as above. Returns fitted and observed evidence and
# attempted inner assignments. Estimates use choices,
# choices/reward and glmnet penalty; observed slow frequency uses percent.
fit_validated_heldout_split <- function(assignment, blocks, seed) {
  selected <- assignment[assignment$fit_eligible, ]
  training <- blocks[match(selected$row_id, blocks$row_id), ]
  counts <- heldout_split_support(assignment)
  rewards <- as.numeric(training$nrew)
  side_support <- cbind(criterion_side_support(rewards[training$side == "right"], "right"),
                        criterion_side_support(rewards[training$side == "left"], "left"))
  key <- assignment[1L, c("mouse", "session", "design", "fold")]
  formula <- "rewards_plus_side"
  penalty <- "lambda.min"
  alpha <- 0.5
  state <- if (nrow(training) < 10L) {
    list(status = "insufficient_blocks", reason = "Fewer than ten eligible classification blocks.")
  } else criterion_fit_eligibility(training, side_support, formula)

  inner_fields <- c("mouse", "session", "design", "fold", "row_id", "block_ix")
  inner <- assignment[FALSE, inner_fields]
  inner$fold_id <- integer()
  warnings <- character()
  summary <- missing_criterion_summary(formula, alpha, penalty, nrow(training))
  if (state$status == "ok") {
    training$fold_id <- make_block_cv_folds(nrow(training), seed, nfolds = 10L)
    inner <- selected[inner_fields]
    inner$fold_id <- training$fold_id
    design <- build_criterion_design(training, formula)
    fitted_summary <- tryCatch(withCallingHandlers({
      fitted <- fit_block_glmnet_cv(design$x, design$y, alpha, design$fold_id)
      warnings <- c(warnings, fitted$warnings)
      extracted <- summarize_criterion_fit(fitted, design, formula, alpha, penalty)$summary_df
      estimates <- unlist(extracted[c("lambda_value", "average_reward_slope", "average_intercept",
                                     "residual_iqr")], use.names = FALSE)
      if (!is.numeric(estimates) || length(estimates) != 4L || any(!is.finite(estimates))) {
        stop("The split fit returned nonfinite or missing estimates.", call. = FALSE)
      }
      extracted
    }, warning = function(condition) {
      warnings <<- c(warnings, conditionMessage(condition))
      invokeRestart("muffleWarning")
    }), error = identity)
    if (inherits(fitted_summary, "error")) {
      state <- list(status = "fit_error", reason = conditionMessage(fitted_summary))
    } else {
      summary <- fitted_summary
    }
  }

  model_fields <- c("model_formula", "model_type", "alpha", "lambda_choice", "lambda_value",
                    "residual_sd", "residual_mad_raw")
  evidence <- cbind(key, counts, seed = seed, summary[model_fields],
                    B = summary$average_reward_slope, A = summary$average_intercept,
                    residual_iqr = summary$residual_iqr, fit_status = state$status, reason = state$reason,
                    warnings = paste(unique(warnings), collapse = " | "), side_support,
                    n_eligible = nrow(training), observed_session_tts(training$tts))
  rownames(evidence) <- rownames(inner) <- NULL
  list(evidence = evidence, inner_folds = inner)
}

# Inputs: verified legacy split_labels and original assignments/blocks. Returns
# rule-independent evidence in the saved split order; only fit-eligible TTS
# values (choices) contribute to the integer denominator and observed features.
recover_heldout_fit_evidence <- function(labels, assignments, blocks) {
  decisions <- c("rule_id", "rule_version", "slope_pass", "intercept_pass", "iqr_pass",
                 "location_pass", "spread_pass", "label", "failure_combination")
  features <- c("n_eligible", names(observed_session_tts(numeric())))
  fitted <- labels[setdiff(names(labels), c(decisions, features))]
  observed <- lapply(seq_len(nrow(fitted)), function(index) {
    selected <- assignments$fit_eligible & assignments$design == fitted$design[index] &
      assignments$fold == fitted$fold[index]
    training <- blocks$tts[match(assignments$row_id[selected], blocks$row_id)]
    cbind(n_eligible = length(training), observed_session_tts(training))
  })
  cbind(fitted, do.call(rbind, observed))
}

# Input: one validated complete assignment. Returns one row of dimensionless
# counts. n_boundary_excluded counts otherwise eligible shared rows only.
heldout_split_support <- function(assignment) {
  shared <- assignment$portion == "shared"
  eligible <- assignment$included
  data.frame(n_original = nrow(assignment), n_shared = sum(shared), n_heldout = sum(!shared),
             n_shared_eligible = sum(shared & eligible), n_heldout_eligible = sum(!shared & eligible),
             n_boundary_excluded = sum(eligible & assignment$predecessor_heldout),
             n_fit = sum(assignment$fit_eligible))
}

# Inputs: assignment and frozen blocks as above, integer-valued seed, and
# logical full_session (all sixteen splits versus one). Returns the verified
# assignment in canonical design, fold and original block order.
validate_heldout_fit_inputs <- function(assignments, blocks, seed, full_session) {
  audit_fields <- c("mouse", "session", "block_ix", "row_id", "is_first_block", "included", "exclusion_reason")
  split_fields <- c("design", "fold")
  membership <- c("portion", "fit_eligible", "predecessor_heldout")
  validate_tts_cv_columns(assignments, c(audit_fields, split_fields, membership), "split assignments")
  if (!is.numeric(seed) || length(seed) != 1L || !is.finite(seed) || seed < 0 ||
      seed > .Machine$integer.max || seed != floor(seed)) {
    stop("The session seed must be a nonnegative integer scalar.", call. = FALSE)
  }
  audit <- unique(assignments[audit_fields])
  expected <- assign_heldout_blocks(audit)
  if (!full_session) {
    key <- unique(assignments[split_fields])
    if (nrow(key) != 1L || anyNA(key)) stop("Expected exactly one split key.", call. = FALSE)
    expected <- expected[expected$design == key$design & expected$fold == key$fold, ]
  }
  key_fields <- c(split_fields, "row_id")
  actual_keys <- do.call(paste, c(assignments[key_fields], sep = "\r"))
  expected_keys <- do.call(paste, c(expected[key_fields], sep = "\r"))
  if (anyDuplicated(actual_keys) || !setequal(actual_keys, expected_keys)) {
    stop("Assignments must contain every original block for each requested split.", call. = FALSE)
  }
  actual <- assignments[match(expected_keys, actual_keys), membership]
  if (!identical(as.list(actual), as.list(expected[membership]))) {
    stop("Split portions and fit eligibility differ from the original block boundaries.", call. = FALSE)
  }
  validate_tts_cv_block_keys(blocks, expected[1L, c("mouse", "session")], "frozen TTS blocks")
  validate_tts_cv_model_inputs(blocks)
  audit_rows <- match(blocks$row_id, audit$row_id)
  if (!setequal(blocks$row_id, audit$row_id[audit$included]) ||
      any(blocks$block_ix != audit$block_ix[audit_rows])) {
    stop("Frozen TTS blocks do not match the eligible split audit keys.", call. = FALSE)
  }
  expected
}
