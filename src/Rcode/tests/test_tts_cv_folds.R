# Acceptance tests for the frozen TTS cohort and within-session CV splits.

# Return the absolute path to src/Rcode as a character scalar.
get_tts_cv_test_root <- function() {
  arguments <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  stopifnot(length(arguments) == 1L)
  script <- normalizePath(sub("^--file=", "", arguments), mustWork = TRUE)
  dirname(dirname(script))
}

# Return named blocks, audit and roster data.frames from a synthetic cohort.
# Each data row represents an original block or a roster session respectively.
# Block indices are session-local, TTS is in choices, and rewards are counts.
make_tts_cv_cohort_fixture <- function() {
  first <- data.frame(
    mouse = "mouse_a", session = "session_a1", block_ix = c(0, 2, 3, 8, 10, 17, 22),
    block_type = c("right_uncued", "left_uncued", "right_uncued", "left_uncued",
                   "right_uncued", "left_uncued", "right_uncued"),
    trials_to_correct = c(2, NA, 0, 3, 4, 1, 8),
    n_rewarded = c(5, 17, 9, 4, 8, 6, 3),
    prev_n_rewarded = c(NA, 5, 17, 9, 4, 8, 6)
  )
  second <- data.frame(
    mouse = "mouse_a", session = "session_a2", block_ix = c(0, 1, 4, 7, 12),
    block_type = "left_uncued", trials_to_correct = c(3, 1, 7, 2, 6),
    n_rewarded = c(2, 5, 2, 7, 4), prev_n_rewarded = c(NA, 2, 5, 2, 7)
  )
  third <- first
  third$mouse <- "mouse_b"
  third$session <- "session_b1"
  third$trials_to_correct[2L] <- 3

  prepared <- prepare_tts_blocks(rbind(first, second, third))
  block_columns <- c("mouse", "session", "block_ix", "row_id", "tts", "nrew", "side",
                     "is_first_block")
  # The frozen modeling inputs need no original source CSVs or raw predictors.
  prepared$blocks <- prepared$blocks[, block_columns]
  prepared$sessions <- data.frame(mouse = c("mouse_a", "mouse_a", "mouse_b"),
                                  session = c("session_a1", "session_a2", "session_b1"),
                                  input_csv = paste0("synthetic_", 1:3, ".csv"))
  prepared
}

# Evaluate an expression in the caller and require an error matching a regex.
# Inputs: unevaluated R expression and character scalar. Returns invisible NULL.
expect_tts_cv_fold_error <- function(expression, pattern) {
  failure <- tryCatch(eval(substitute(expression), parent.frame()), error = identity)
  stopifnot(inherits(failure, "error"), grepl(pattern, conditionMessage(failure), ignore.case = TRUE))
  invisible(NULL)
}

# Write one synthetic snapshot to a new directory (character scalar path).
# cohort is a list of blocks, audit and roster data.frames with fixture units.
# Returns the directory path as a character scalar.
write_tts_cv_cohort_fixture <- function(directory, cohort) {
  stopifnot(dir.create(directory))
  utils::write.csv(cohort$blocks, file.path(directory, "blocks.csv"), row.names = FALSE)
  utils::write.csv(cohort$audit, file.path(directory, "audit.csv"), row.names = FALSE)
  utils::write.csv(cohort$sessions, file.path(directory, "session_paths.csv"), row.names = FALSE)
  directory
}

# Check fixture eligibility and lag across a dropped block before loading it.
# Input: no arguments. Returns invisible NULL.
test_tts_cv_prepared_fixture <- function() {
  cohort <- make_tts_cv_cohort_fixture()
  first_session <- cohort$blocks[cohort$blocks$session == "session_a1", ]
  stopifnot(identical(as.numeric(first_session$block_ix), c(3, 8, 10, 17, 22)))
  stopifnot(first_session$tts[1L] == 0, first_session$nrew[1L] == 17)
  first_audit <- cohort$audit[cohort$audit$session == "session_a1", ]
  stopifnot(!first_audit$included[1L], first_audit$is_first_block[1L],
            grepl("first_block", first_audit$exclusion_reason[1L], fixed = TRUE))
  stopifnot(!first_audit$included[2L], !first_audit$is_first_block[2L],
            first_audit$exclusion_reason[2L] == "invalid_tts")
  invisible(NULL)
}

# Check snapshot reconciliation by original block identity and roster ownership.
# Input: data_directory, a character scalar path inside the project for scratch
# CSVs, which are removed on exit. Returns invisible NULL.
test_read_tts_cv_cohort <- function(data_directory) {
  fixture <- make_tts_cv_cohort_fixture()
  if (!dir.exists(data_directory)) stopifnot(dir.create(data_directory))
  directory <- tempfile("test_tts_cv_", tmpdir = data_directory)
  stopifnot(dir.create(directory))
  on.exit(unlink(directory, recursive = TRUE))

  # Files may be ordered independently. Keep an audited, zero-support session.
  fixture$audit <- fixture$audit[rev(seq_len(nrow(fixture$audit))), ]
  empty_session <- fixture$sessions[1L, ]
  empty_session$session <- "session_empty"
  fixture$sessions <- rbind(fixture$sessions, empty_session)
  actual <- read_tts_cv_cohort(write_tts_cv_cohort_fixture(file.path(directory, "valid"), fixture))
  stopifnot(setequal(actual$sessions$session, fixture$sessions$session),
            setequal(actual$audit$row_id, fixture$audit$row_id),
            setequal(actual$blocks$row_id, actual$audit$row_id[actual$audit$included]))
  block_order <- match(fixture$blocks$row_id, actual$blocks$row_id)
  actual_blocks <- actual$blocks[block_order, ]
  stopifnot(identical(actual_blocks$row_id, fixture$blocks$row_id), !any(actual_blocks$is_first_block),
            all(actual_blocks$block_ix == fixture$blocks$block_ix),
            all(actual_blocks$tts == fixture$blocks$tts), all(actual_blocks$nrew == fixture$blocks$nrew),
            identical(actual_blocks$side, fixture$blocks$side),
            identical(levels(actual_blocks$side), c("right", "left")))
  audit_order <- match(fixture$audit$row_id, actual$audit$row_id)
  stopifnot(identical(actual$audit$included[audit_order], fixture$audit$included),
            identical(actual$audit$is_first_block[audit_order], fixture$audit$is_first_block),
            identical(actual$audit$exclusion_reason[audit_order], fixture$audit$exclusion_reason))

  missing_block <- fixture
  missing_block$blocks <- fixture$blocks[-1L, ]
  path <- write_tts_cv_cohort_fixture(file.path(directory, "missing_block"), missing_block)
  expect_tts_cv_fold_error(read_tts_cv_cohort(path), "audit|includ|reconcil")

  conflicting_key <- fixture
  included_row <- which(fixture$audit$row_id == fixture$blocks$row_id[1L])
  conflicting_key$audit$block_ix[included_row] <- 109
  path <- write_tts_cv_cohort_fixture(file.path(directory, "conflicting_key"), conflicting_key)
  expect_tts_cv_fold_error(read_tts_cv_cohort(path), "block_ix|row_id|identity|key")

  duplicate_audit <- fixture
  excluded_row <- which(!fixture$audit$included)[1L]
  duplicate_audit$audit <- rbind(fixture$audit, fixture$audit[excluded_row, ])
  path <- write_tts_cv_cohort_fixture(file.path(directory, "duplicate_audit"), duplicate_audit)
  expect_tts_cv_fold_error(read_tts_cv_cohort(path), "duplicate|unique")

  unknown_owner <- fixture
  unknown_owner$audit$mouse[excluded_row] <- "other_mouse"
  unknown_owner$audit$row_id[excluded_row] <- paste(
    unknown_owner$audit$mouse[excluded_row], unknown_owner$audit$session[excluded_row],
    unknown_owner$audit$block_ix[excluded_row], sep = "::"
  )
  path <- write_tts_cv_cohort_fixture(file.path(directory, "unknown_owner"), unknown_owner)
  expect_tts_cv_fold_error(read_tts_cv_cohort(path), "mouse|owner|roster|session")
  invisible(NULL)
}

# Check shared block coverage, session balance, ordering and RNG isolation.
# Input: no arguments. Returns invisible NULL.
test_tts_cv_balanced_reproducible_folds <- function() {
  fixture <- make_tts_cv_cohort_fixture()
  blocks <- fixture$blocks
  sessions <- fixture$sessions
  set.seed(642L)
  caller_seed <- .Random.seed
  result <- assign_tts_cv_folds(blocks, sessions, requested_k = 3L, seed = 17L)
  stopifnot(identical(.Random.seed, caller_seed), isTRUE(result$feasible),
            identical(result$requested_k, 3L), identical(result$used_k, 3L))
  manifest <- result$manifest
  stopifnot(is.data.frame(manifest), nrow(manifest) == nrow(blocks),
            all(c("row_id", "mouse", "session", "block_ix", "fold") %in% names(manifest)),
            !anyDuplicated(manifest$row_id), setequal(manifest$row_id, blocks$row_id),
            is.integer(manifest$fold), setequal(manifest$fold, seq_len(result$used_k)))
  block_order <- match(manifest$row_id, blocks$row_id)
  stopifnot(identical(manifest$session, blocks$session[block_order]),
            identical(manifest$mouse, blocks$mouse[block_order]),
            all(manifest$block_ix == blocks$block_ix[block_order]))

  test_counts <- table(manifest$session, manifest$fold)
  stopifnot(setequal(rownames(test_counts), sessions$session), all(test_counts > 0L),
            all(test_counts < rowSums(test_counts)),
            all(apply(test_counts, 1L, max) - apply(test_counts, 1L, min) <= 1L))

  reversed <- assign_tts_cv_folds(blocks[rev(seq_len(nrow(blocks))), ], sessions[3:1, ],
                                  requested_k = 3L, seed = 17L)
  reversed_order <- match(manifest$row_id, reversed$manifest$row_id)
  stopifnot(identical(manifest$fold, reversed$manifest$fold[reversed_order]))
  changed_seed <- assign_tts_cv_folds(blocks, sessions, requested_k = 3L, seed = 92L)
  changed_order <- match(manifest$row_id, changed_seed$manifest$row_id)
  stopifnot(any(manifest$fold != changed_seed$manifest$fold[changed_order]))
  invisible(NULL)
}

# Check training-side support by independently counting the complement of each fold.
# Input: no arguments. Returns invisible NULL.
test_tts_cv_training_support <- function() {
  fixture <- make_tts_cv_cohort_fixture()
  result <- assign_tts_cv_folds(fixture$blocks, fixture$sessions, requested_k = 3L, seed = 17L)
  support <- result$training_support
  expected_columns <- c("fold", "mouse", "session", "side", "n_blocks", "n_distinct_nrew")
  stopifnot(is.data.frame(support), all(expected_columns %in% names(support)),
            nrow(support) == 3L * nrow(fixture$sessions) * 2L,
            !anyDuplicated(support[, c("fold", "session", "side")]),
            setequal(support$fold, seq_len(result$used_k)),
            setequal(support$session, fixture$sessions$session),
            setequal(as.character(support$side), c("right", "left")),
            all(support$mouse == fixture$sessions$mouse[match(support$session, fixture$sessions$session)]))
  for (fold in seq_len(result$used_k)) {
    test_ids <- result$manifest$row_id[result$manifest$fold == fold]
    train <- fixture$blocks[!fixture$blocks$row_id %in% test_ids, ]
    fold_support <- support[support$fold == fold, ]
    for (row in seq_len(nrow(fold_support))) {
      reward_counts <- train$nrew[train$session == fold_support$session[row] &
                                    as.character(train$side) == as.character(fold_support$side[row])]
      stopifnot(fold_support$n_blocks[row] == length(reward_counts),
                fold_support$n_distinct_nrew[row] == length(unique(reward_counts)))
    }
  }
  absent_side <- support$session == "session_a2" & support$side == "right"
  stopifnot(sum(absent_side) == 3L, all(support$n_blocks[absent_side] == 0L))
  invisible(NULL)
}

# Check K reduction and infeasibility using the entire owned session roster.
# Input: no arguments. Returns invisible NULL.
test_tts_cv_fold_feasibility <- function() {
  fixture <- make_tts_cv_cohort_fixture()
  blocks <- fixture$blocks
  sessions <- fixture$sessions
  reduced <- assign_tts_cv_folds(blocks, sessions, requested_k = 10L, seed = 17L)
  support <- reduced$support[match(sessions$session, reduced$support$session), ]
  stopifnot(isTRUE(reduced$feasible), identical(reduced$requested_k, 10L),
            identical(reduced$used_k, 4L), nrow(reduced$manifest) == nrow(blocks),
            identical(support$mouse, sessions$mouse), identical(support$session, sessions$session),
            all(support$n_eligible == c(5L, 4L, 6L)),
            identical(support$limiting, c(FALSE, TRUE, FALSE)))

  short_blocks <- blocks[blocks$session != "session_a2" | blocks$block_ix == 1L, ]
  short <- assign_tts_cv_folds(short_blocks, sessions, requested_k = 10L, seed = 17L)
  stopifnot(identical(short$feasible, FALSE), identical(short$requested_k, 10L),
            identical(short$used_k, 1L), is.data.frame(short$manifest), nrow(short$manifest) == 0L,
            is.data.frame(short$training_support), nrow(short$training_support) == 0L,
            identical(short$support$session[short$support$limiting], "session_a2"))

  zero_blocks <- blocks[blocks$session != "session_a2", ]
  zero <- assign_tts_cv_folds(zero_blocks, sessions, requested_k = 10L, seed = 17L)
  zero_session <- zero$support[zero$support$session == "session_a2", ]
  stopifnot(identical(zero$feasible, FALSE), identical(zero$used_k, 0L), nrow(zero$manifest) == 0L,
            nrow(zero_session) == 1L, zero_session$n_eligible == 0L, isTRUE(zero_session$limiting),
            setequal(zero$support$session, sessions$session))

  one_fold <- assign_tts_cv_folds(blocks, sessions, requested_k = 1L, seed = 17L)
  stopifnot(identical(one_fold$feasible, FALSE), identical(one_fold$requested_k, 1L),
            identical(one_fold$used_k, 1L), nrow(one_fold$manifest) == 0L)
  invisible(NULL)
}

# Check malformed block keys and conflicting roster entries fail explicitly.
# Input: no arguments. Returns invisible NULL.
test_tts_cv_invalid_fold_keys <- function() {
  fixture <- make_tts_cv_cohort_fixture()
  blocks <- fixture$blocks
  sessions <- fixture$sessions
  duplicate <- rbind(blocks, blocks[1L, ])
  expect_tts_cv_fold_error(assign_tts_cv_folds(duplicate, sessions, 3L, 17L), "duplicate|unique")
  blank_id <- blocks
  blank_id$row_id[1L] <- ""
  expect_tts_cv_fold_error(assign_tts_cv_folds(blank_id, sessions, 3L, 17L), "row_id|key|identity")
  expect_tts_cv_fold_error(assign_tts_cv_folds(blocks, sessions[-1L, ], 3L, 17L), "session|roster")
  sessions$mouse[1L] <- "different_mouse"
  expect_tts_cv_fold_error(assign_tts_cv_folds(blocks, sessions, 3L, 17L), "mouse|owner|roster")
  invisible(NULL)
}

rcode_root <- get_tts_cv_test_root()
source(file.path(rcode_root, "tts_data.R"))
test_tts_cv_prepared_fixture()

for (filename in c("tts_cv.R", "run_tts_cv.R")) {
  implementation <- file.path(rcode_root, filename)
  if (file.exists(implementation)) source(implementation)
}
required_functions <- c("read_tts_cv_cohort", "assign_tts_cv_folds")
missing_functions <- required_functions[!vapply(required_functions, exists, logical(1), mode = "function")]
if (length(missing_functions)) {
  stop("Missing TTS CV functions: ", paste(missing_functions, collapse = ", "), call. = FALSE)
}

test_read_tts_cv_cohort(file.path(dirname(dirname(rcode_root)), "data"))
test_tts_cv_balanced_reproducible_folds()
test_tts_cv_training_support()
test_tts_cv_fold_feasibility()
test_tts_cv_invalid_fold_keys()
cat("All TTS CV cohort and fold tests passed.\n")
