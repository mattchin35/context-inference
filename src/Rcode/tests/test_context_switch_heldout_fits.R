# Acceptance tests for split-specific TTS fitting and label reproducibility.

# Inputs: sourced held-out module, integer original block count, and character
# full session ID. Returns audit, frozen TTS blocks and 16 assignments. TTS is
# behavioral choices and nrew is rewarded trials in the previous block.
heldout_fit_fixture <- function(module, n = 60L, session = "CT999_2026-06-09_143852") {
  position <- seq_len(n)
  audit <- data.frame(mouse = "CT999", session = session, block_ix = 2L * position)
  audit$row_id <- with(audit, paste(mouse, session, block_ix, sep = "::"))
  audit$is_first_block <- position == 1L
  audit$included <- !audit$is_first_block
  audit$exclusion_reason <- ifelse(audit$included, "", "first_block")
  left <- position %% 2L == 0L
  nrew <- (2L * position + position %/% 2L) %% 7L
  blocks <- transform(audit[c("mouse", "session", "block_ix", "row_id")],
                      tts = 3 + 0.25 * nrew + 0.8 * left + 0.19 * cos(position),
                      nrew = nrew, side = factor(ifelse(left, "left", "right")))
  list(audit = audit, blocks = blocks[audit$included, ],
       assignments = module$assign_heldout_blocks(audit))
}

# Inputs: assignment data.frame, design string and integer fold. Returns one
# original-session split with both portions, preserving assignment order.
select_heldout_fit_split <- function(assignments, design, fold = 1L) {
  assignments[assignments$design == design & assignments$fold == fold, ]
}

# Inputs: split result, expected fit status, and usable integer block count.
# Checks unavailable feature values and inner-fold coverage. Returns NULL.
check_unavailable_heldout_fit <- function(result, status, usable, attempted = FALSE) {
  label <- result$label
  fields <- c("B", "A", "residual_iqr", "lambda_value")
  stopifnot(nrow(label) == 1L, label$fit_status == status, label$label == "unavailable",
            label$n_fit == usable, nzchar(label$reason), is.character(label$warnings),
            all(vapply(label[fields], is.numeric, logical(1))), all(is.na(label[fields])),
            nrow(result$inner_folds) == if (attempted) usable else 0L)
}

# Input: sourced held-out module. Checks the ten-row minimum and fit support
# strictly within the shared set after exclusions. Returns NULL.
test_heldout_fit_eligibility <- function(module) {
  f <- heldout_fit_fixture(module, 21L)
  split <- select_heldout_fit_split(f$assignments, "chronological")
  check_unavailable_heldout_fit(module$fit_split_label(split, f$blocks, 12345L), "insufficient_blocks", 9L)

  f <- heldout_fit_fixture(module, 22L)
  split <- select_heldout_fit_split(f$assignments, "chronological")
  fit <- function(blocks) module$fit_split_label(split, blocks, 12345L)
  original <- fit(f$blocks)
  stopifnot(original$label$fit_status == "ok", original$label$n_fit == 10L,
            nrow(original$inner_folds) == 10L, identical(sort(original$inner_folds$fold_id), 1:10))
  training <- f$blocks$row_id %in% split$row_id[split$fit_eligible]
  blocks <- f$blocks
  blocks$tts[training] <- 3
  check_unavailable_heldout_fit(fit(blocks), "constant_response", 10L)
  blocks <- f$blocks
  blocks$side[training] <- "right"
  missing_side <- fit(blocks)
  check_unavailable_heldout_fit(missing_side, "missing_side", 10L)
  stopifnot(missing_side$label$left_n_blocks == 0L)
  blocks <- f$blocks
  blocks$nrew[training] <- ifelse(blocks$side[training] == "left", 2, 3)
  no_variation <- fit(blocks)
  check_unavailable_heldout_fit(no_variation, "insufficient_side_variation", 10L)
  stopifnot(no_variation$label$left_n_distinct_nrew == 1L, no_variation$label$right_n_distinct_nrew == 1L)
  blocks$nrew[training & blocks$side == "right"] <- f$blocks$nrew[training & blocks$side == "right"]
  supported <- fit(blocks)
  stopifnot(supported$label$fit_status == "ok", supported$label$left_n_distinct_nrew == 1L,
            supported$label$right_n_distinct_nrew > 1L)

  f <- heldout_fit_fixture(module)
  audit <- f$audit
  audit$included[25L] <- FALSE
  audit$exclusion_reason[25L] <- "invalid_tts"
  split <- select_heldout_fit_split(module$assign_heldout_blocks(audit), "five_fold", 2L)
  blocks <- f$blocks[f$blocks$block_ix != audit$block_ix[25L], ]
  result <- module$fit_split_label(split, blocks, 12345L)
  stopifnot(result$label$n_shared_eligible == 46L, result$label$n_boundary_excluded == 0L,
            result$label$n_fit == 46L)
}

# Inputs: module, 60-block fixture and logical flags choosing the synthetic
# correct follow-ups. Returns a count grid from validated split assignments.
# Each original block contributes an accuracy anchor and one follow-up.
heldout_fit_behavior <- function(module, f, success) {
  keys <- c("mouse", "session", "block_ix", "row_id")
  audit <- f$audit
  side <- ifelse(seq_len(nrow(audit)) %% 2L == 0L, "left", "right")
  accuracy <- "post_first_correct_accuracy"
  choices <- rbind(transform(audit[keys], outcome = accuracy, stratum = side, position = 0L, success = TRUE),
                   transform(audit[keys], outcome = accuracy, stratum = side, position = 1L, success = success))
  reference <- module$heldout_count_grid()
  reference$mouse <- audit$mouse[1L]
  reference$session <- audit$session[1L]
  reference$blocks <- reference$successes <- 0L
  for (stratum in c("combined", "left", "right")) {
    rows <- reference$outcome == accuracy & reference$stratum == stratum & reference$position < 2L
    stratum_blocks <- stratum == "combined" | side == stratum
    reference$blocks[rows] <- sum(stratum_blocks)
    reference$successes[rows] <- c(sum(stratum_blocks), sum(success[stratum_blocks]))
  }
  prepared <- list(choices = choices, block_evidence = transform(audit, in_frozen_audit = TRUE))
  module$count_split_choices(f$assignments, prepared, reference)
}

# Input: sourced held-out module. Checks training-order and CV parity against
# the existing additive criterion and invariance to altered held-out evidence.
# Returns NULL.
test_heldout_fit_parity <- function(module) {
  f <- heldout_fit_fixture(module)
  split <- select_heldout_fit_split(f$assignments, "five_fold", 2L)
  heldout <- split$portion == "heldout"
  training <- f$blocks[match(split$row_id[split$fit_eligible], f$blocks$row_id), ]
  training$fold_id <- module$make_block_cv_folds(nrow(training), 12345L, nfolds = 10L)
  result <- module$fit_split_label(split[60:1, ], f$blocks[59:1, ], 12345L)
  label <- result$label
  stopifnot(label$mouse == training$mouse[1L], label$session == training$session[1L],
            label$design == "five_fold", label$fold == 2L, label$seed == 12345L,
            label$rule_id == "fitted_primary", label$rule_version == "1",
            label$model_formula == "rewards_plus_side", label$lambda_choice == "lambda.min",
            label$n_original == 60L, label$n_shared == 48L, label$n_heldout == 12L,
            label$n_shared_eligible == 47L, label$n_heldout_eligible == 12L,
            label$n_boundary_excluded == 1L, label$n_fit == 46L,
            label$fit_status == "ok", is.character(label$warnings))
  stopifnot(identical(result$inner_folds$row_id, training$row_id),
            identical(result$inner_folds$fold_id, training$fold_id),
            all(result$inner_folds$block_ix == training$block_ix),
            all(result$inner_folds$mouse == label$mouse & result$inner_folds$session == label$session &
                result$inner_folds$design == label$design & result$inner_folds$fold == label$fold))
  criterion <- module$fit_criterion_session(training[1L, c("mouse", "session")], training)
  feature <- subset(criterion$features, model_formula == "rewards_plus_side" & lambda_choice == "lambda.min")
  residuals <- subset(criterion$predictions, model_formula == "rewards_plus_side" & lambda_choice == "lambda.min")$residual
  actual <- c(label$lambda_value, label$B, label$A, label$residual_iqr)
  expected <- c(feature$lambda_value, feature$average_reward_slope, feature$average_intercept,
                stats::IQR(residuals, type = 7L))
  passes <- c(abs(expected[2L]) < 0.5, expected[3L] <= 4, expected[4L] <= 3)
  stopifnot(feature$status == "ok", length(residuals) == 46L, label$lambda_value > 0, label$B != 0,
            isTRUE(all.equal(actual, expected, tolerance = 1e-12)),
            identical(c(label$slope_pass, label$intercept_pass, label$iqr_pass), passes),
            label$label == if (all(passes)) "criterion-met" else "criterion-unmet")

  changed <- f$blocks
  changed$tts[changed$row_id %in% split$row_id[heldout | split$predecessor_heldout]] <- 20
  changed$nrew[changed$row_id %in% split$row_id[heldout | split$predecessor_heldout]] <- 990
  changed_fit <- module$fit_split_label(split, changed, 12345L)
  stopifnot(identical(result, changed_fit))
  observed <- module$observed_session_tts(training$tts)
  stopifnot(is.data.frame(result$evidence), identical(result$evidence[names(observed)], observed),
            result$evidence$n_eligible == nrow(training),
            identical(result$evidence[c("B", "A", "residual_iqr", "fit_status")],
                      result$label[c("B", "A", "residual_iqr", "fit_status")]))
  rules <- module$tts_expanded_session_rules()
  labels <- module$evaluate_tts_rules(result$evidence, rules)
  stopifnot(identical(labels, module$evaluate_tts_rules(changed_fit$evidence, rules)),
            identical(labels$design, rep("five_fold", 7L)), all(labels$fold == 2L),
            identical(labels$label[1L], label$label))
  before <- heldout_fit_behavior(module, f, rep(FALSE, nrow(split)))
  after <- heldout_fit_behavior(module, f, heldout)
  cell <- before$design == "five_fold" & before$fold == 2L & before$portion == "heldout" &
    before$outcome == "post_first_correct_accuracy" & before$stratum == "combined" & before$position == 1L
  stopifnot(before$successes[cell] == 0L, after$successes[cell] == 12L,
            before$blocks[cell] == 12L, after$blocks[cell] == 12L)
}

# Input: sourced held-out module. Injects a fit error and substitutes feature
# values immediately around the scientific limits. Returns NULL.
test_heldout_fit_cutoffs <- function(module) {
  f <- heldout_fit_fixture(module)
  split <- select_heldout_fit_split(f$assignments, "five_fold", 2L)
  fit <- function() module$fit_split_label(split, f$blocks, 12345L)
  original_fit <- module$fit_block_glmnet_cv
  original_summary <- module$summarize_criterion_fit
  on.exit({
    module$fit_block_glmnet_cv <- original_fit
    module$summarize_criterion_fit <- original_summary
  })
  module$fit_block_glmnet_cv <- function(x, y, alpha, fold_id, lambda = NULL) {
    stop("Synthetic solver failure.")
  }
  failed <- fit()
  check_unavailable_heldout_fit(failed, "fit_error", 46L, attempted = TRUE)
  stopifnot(grepl("Synthetic solver failure", failed$label$reason, fixed = TRUE))
  module$fit_block_glmnet_cv <- original_fit
  fixture <- data.frame(B = c(0.5 - 1e-10, 0.5, -0.5, 0, 0, Inf),
                        A = c(4, 4, 4, 4 + 1e-10, 4, 4),
                        IQR = c(3, 3, 3, 3, 3 + 1e-10, 3))
  module$summarize_criterion_fit <- function(fitted, design, formula, alpha, penalty) {
    out <- original_summary(fitted, design, formula, alpha, penalty)
    out$summary_df$average_reward_slope <- input$B
    out$summary_df$average_intercept <- input$A
    out$summary_df$residual_iqr <- input$IQR
    out$residuals[] <- rep(c(0, input$IQR), each = length(out$residuals) / 2L)
    out$predicted_tts <- unname(design$y - out$residuals)
    out
  }
  for (index in seq_len(nrow(fixture))) {
    input <- fixture[index, ]
    result <- fit()
    label <- result$label
    if (is.finite(input$B)) {
      flags <- c(abs(input$B) < 0.5, input$A <= 4, input$IQR <= 3)
      stopifnot(identical(c(label$slope_pass, label$intercept_pass, label$iqr_pass), flags),
                label$label == if (all(flags)) "criterion-met" else "criterion-unmet")
    } else {
      stopifnot(label$label == "unavailable", label$fit_status == "fit_error", nzchar(label$reason))
    }
  }
}

# Input: sourced held-out module. Runs the same session jobs serially, in
# parallel when supported, and as one standalone split. Returns NULL.
test_heldout_fit_execution <- function(module) {
  fixtures <- list(heldout_fit_fixture(module, 26L), heldout_fit_fixture(module, 28L, "CT999_2026-06-10_143852"))
  job <- function(index) {
    f <- fixtures[[index]]
    module$fit_heldout_session_labels(f$assignments, f$blocks, 12344L + index)
  }
  serial <- lapply(seq_along(fixtures), job)
  if (.Platform$OS.type != "windows") {
    stopifnot(identical(serial, parallel::mclapply(seq_along(fixtures), job, mc.cores = 2L, mc.set.seed = FALSE)))
  }
  for (index in seq_along(serial)) {
    result <- serial[[index]]
    f <- fixtures[[index]]
    split <- select_heldout_fit_split(f$assignments, "five_fold", 2L)
    single <- module$fit_split_label(split, f$blocks, 12344L + index)
    label <- subset(result$label, design == "five_fold" & fold == 2L)
    inner <- subset(result$inner_folds, design == "five_fold" & fold == 2L)
    rownames(label) <- rownames(inner) <- NULL
    stopifnot(nrow(result$label) == 16L, identical(single$label, label),
              identical(single$inner_folds, inner))
  }
  f <- fixtures[[1L]]
  split <- select_heldout_fit_split(f$assignments, "five_fold", 2L)
  wrong <- f$blocks
  wrong$block_ix[1L] <- 999L
  missing <- f$blocks[-1L, ]
  for (blocks in list(wrong, missing)) {
    stopifnot(inherits(tryCatch(module$fit_split_label(split, blocks, 12345L), error = identity), "error"))
  }
  split$fit_eligible[split$portion == "heldout"] <- TRUE
  stopifnot(inherits(tryCatch(module$fit_split_label(split, f$blocks, 12345L), error = identity), "error"))
}

implementation <- "src/Rcode/context_switch_heldout_fits.R"
if (!file.exists(implementation)) stop("Missing held-out split fit implementation.", call. = FALSE)
module <- new.env(parent = globalenv())
source("src/Rcode/context_switch_heldout_blocks.R", local = module)
source(implementation, local = module)
test_heldout_fit_eligibility(module)
test_heldout_fit_parity(module)
test_heldout_fit_cutoffs(module)
test_heldout_fit_execution(module)
cat("All held-out split fit tests passed.\n")
