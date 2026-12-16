# Args: directory (absolute path), session (full ID), frozen_ids (five block
# IDs). Returns roster, frozen block tables and raw/detail trial fixtures.
# Raw times are epoch seconds. Action codes are 0=right and 1=left.
engagement_fixture <- function(directory, session = "CT999_2026-06-09_143852", frozen_ids = 0:4) {
  mouse <- substr(session, 1L, 5L)
  stem <- file.path(directory, session)
  owner <- data.frame(mouse = mouse, session = session, input_csv = paste0(stem, "_block_performance.csv"))
  block <- rep(1:5, c(3L, 4L, 2L, 2L, 2L))
  side <- c("right", "left", "left", "right", "left")
  action <- c(0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1)
  start <- 1700000000 + 30 * seq_along(block)
  raw <- data.frame(
    session_ID = session, cur_trial = c(12L, 0:11), cur_block = 10L * block,
    state = paste0(side[block], "_patch"), action = as.character(action),
    correct = as.integer(action == as.integer(side[block] == "left")),
    reward = as.integer(seq_along(block) %in% c(1L, 5L, 8L, 13L)),
    experimenter_reward_given = 0L, trial_outcome = "choice",
    start_time = start, choice_time = start + seq_along(block)
  )
  # The accuracy detail intentionally masks correctness before its anchor.
  detail <- data.frame(cur_trial = raw$cur_trial, trial_cur_block = raw$cur_block,
                       block_ix = frozen_ids[block], correct_side = side[block],
                       correct = ifelse(raw$correct == 1L, "True", "None"))
  audit <- data.frame(mouse = mouse, session = session, block_ix = frozen_ids,
                      row_id = paste(mouse, session, frozen_ids, sep = "::"),
                      is_first_block = seq_along(frozen_ids) == 1L,
                      included = c(FALSE, TRUE, TRUE, FALSE, TRUE),
                      exclusion_reason = c("first_block", "", "", "invalid_tts", ""))
  blocks <- transform(audit, side = side)
  list(owner = owner, audit = audit, blocks = blocks[blocks$included, ], raw = raw, detail = detail)
}

# Args: R module and engagement fixture. Returns aligned attempts, one row per
# trial in raw file order, with elapsed and absolute times measured in seconds.
read_engagement_fixture <- function(module, fixture) {
  stem <- sub("_block_performance.csv$", "", fixture$owner$input_csv)
  utils::write.csv(fixture$raw, paste0(stem, "_trials.csv"), row.names = FALSE, na = "None")
  utils::write.csv(fixture$detail, paste0(stem, "_post_first_correct_accuracy_trials.csv"),
                   row.names = FALSE, na = "None")
  module$read_engagement_trials(fixture$owner, fixture$audit, fixture$blocks)
}

# Args: lazy R expression and expected diagnostic regex. Returns invisible NULL
# when the expression fails with a diagnostic identifying the relevant input.
expect_engagement_error <- function(expr, pattern) {
  error <- tryCatch({ force(expr); NULL }, error = identity)
  if (is.null(error) || !grepl(pattern, conditionMessage(error), ignore.case = TRUE)) {
    observed <- if (is.null(error)) "no error" else conditionMessage(error)
    stop("Expected an error matching ", pattern, "; saw ", observed, call. = FALSE)
  }
  invisible(NULL)
}

# Args: R module and absolute scratch directory. Returns invisible NULL after
# checking raw sequence, remaps, frozen block coverage and rejected joins.
test_engagement_alignment <- function(module, directory) {
  fixture <- engagement_fixture(directory)
  aligned <- read_engagement_fixture(module, fixture)
  shuffled <- fixture
  shuffled$detail <- fixture$detail[c(7:13, 1:6), ]
  stopifnot(identical(read_engagement_fixture(module, shuffled), aligned),
            all(aligned$mouse == fixture$owner$mouse), all(aligned$session == fixture$owner$session),
            identical(as.integer(aligned$cur_trial), fixture$raw$cur_trial),
            identical(as.integer(aligned$block_ix), fixture$detail$block_ix),
            identical(as.character(aligned$correct_side), fixture$detail$correct_side))

  bad <- fixture
  bad$raw$cur_trial[2L] <- bad$raw$cur_trial[1L]
  expect_engagement_error(read_engagement_fixture(module, bad), "trial|key")
  bad <- fixture
  bad$detail$cur_trial[2L] <- bad$detail$cur_trial[1L]
  expect_engagement_error(read_engagement_fixture(module, bad), "trial|key")
  bad <- fixture
  bad$detail <- bad$detail[-2L, ]
  expect_engagement_error(read_engagement_fixture(module, bad), "trial|key")
  bad <- fixture
  bad$raw$cur_trial[2L] <- NA_integer_
  expect_engagement_error(read_engagement_fixture(module, bad), "trial|key")
  bad <- fixture
  bad$raw$session_ID[2L] <- "CT998_2026-06-09_143852"
  expect_engagement_error(read_engagement_fixture(module, bad), "session")
  bad <- fixture
  bad$detail$trial_cur_block[2L] <- 20L
  expect_engagement_error(read_engagement_fixture(module, bad), "block")
  bad <- fixture
  bad$detail$block_ix[2L] <- 1L
  expect_engagement_error(read_engagement_fixture(module, bad), "block")
  bad <- fixture
  bad$raw$cur_block[2L] <- bad$detail$trial_cur_block[2L] <- 99L
  expect_engagement_error(read_engagement_fixture(module, bad), "block")
  bad <- fixture
  keep <- bad$detail$block_ix != 3L
  bad$raw <- bad$raw[keep, ]
  bad$detail <- bad$detail[keep, ]
  expect_engagement_error(read_engagement_fixture(module, bad), "block")
  bad <- fixture
  bad$blocks$side[bad$blocks$block_ix == 1L] <- "right"
  expect_engagement_error(read_engagement_fixture(module, bad), "side")
  bad <- fixture
  bad$detail$correct_side[5L] <- "right"
  expect_engagement_error(read_engagement_fixture(module, bad), "side")
  invisible(NULL)
}

# Args: fixture and extra frozen-style block ID (integer scalar). Returns the
# fixture with a timed, unassisted attempt outside the frozen audit boundary.
with_extra_engagement_block <- function(fixture, extra_id) {
  raw <- transform(tail(fixture$raw, 1L), cur_trial = 13L, cur_block = 60L,
                   start_time = start_time + 30, choice_time = start_time + 50)
  detail <- transform(tail(fixture$detail, 1L), cur_trial = 13L, trial_cur_block = 60L,
                      block_ix = extra_id)
  fixture$raw <- rbind(fixture$raw, raw)
  fixture$detail <- rbind(fixture$detail, detail)
  fixture
}

# Args: R module and absolute scratch directory. Returns invisible NULL after
# checking the three designated terminal exceptions and rejection of others.
test_engagement_terminal <- function(module, directory) {
  terminal_ids <- c("CT016_2026-05-10_170741" = 79L, "CT024_2026-05-25_173624" = 64L,
                    "CT024_2026-06-03_143126" = 54L)
  for (session in names(terminal_ids)) {
    terminal_id <- terminal_ids[[session]]
    fixture <- engagement_fixture(directory, session, c(0L, terminal_id - 4:1))
    base <- read_engagement_fixture(module, fixture)
    trimmed <- read_engagement_fixture(module, with_extra_engagement_block(fixture, terminal_id))
    stopifnot(identical(trimmed$cur_trial, base$cur_trial))
    result <- module$summarize_engagement_session(trimmed)
    stopifnot(result$session_counts$n_attempts == 13L,
              result$session_counts$manual_reward_denominator == 13L,
              result$session_selections$n_timed[result$session_selections$selection == "all_choices"] == 13L)
    expect_engagement_error(read_engagement_fixture(module, with_extra_engagement_block(fixture, terminal_id + 1L)),
                            "terminal|block")
  }
  fixture <- engagement_fixture(directory)
  expect_engagement_error(read_engagement_fixture(module, with_extra_engagement_block(fixture, 5L)), "terminal|block")
  invisible(NULL)
}

# Args: session result and session selection ID (character scalar). Returns its
# unique row containing the number timed and latency median/IQR in seconds.
engagement_selection <- function(result, name) {
  rows <- result$session_selections[result$session_selections$selection == name, ]
  stopifnot(nrow(rows) == 1L)
  rows
}

# Args: result from summarize_engagement_session(), owner keys and expected
# counts plus medians/IQRs in seconds. Returns invisible NULL on agreement.
check_engagement_selections <- function(result, owner, n_timed, median_s, iqr_s) {
  selection_ids <- c("all_choices", "first_choice", "first_correct", "after_first_correct",
                     "after_reward", "after_omission", "after_incorrect", "side_switch", "side_repeat")
  rows <- result$session_selections
  stopifnot(nrow(rows) == length(selection_ids), !anyDuplicated(rows$selection),
            setequal(rows$selection, selection_ids), all(rows$mouse == owner$mouse),
            all(rows$session == owner$session))
  rows <- rows[match(selection_ids, rows$selection), ]
  stopifnot(all(rows$n_timed == n_timed), isTRUE(all.equal(rows$median_s, median_s)),
            isTRUE(all.equal(rows$iqr_s, iqr_s)))
  invisible(NULL)
}

# Args: R module and absolute scratch directory. Returns invisible NULL after
# checking all selection counts, type-7 IQRs, medians and both contrast signs.
test_engagement_session_values <- function(module, directory) {
  fixture <- engagement_fixture(directory)
  counts <- c(13, 3, 2, 1, 3, 2, 3, 5, 3)
  medians <- c(7, 10, 9, 6, 6, 5, 11, 7, 6)
  iqrs <- c(6, 4, 4, NA_real_, 3.5, 2, 4, 4, 4.5)
  aligned <- read_engagement_fixture(module, fixture)
  result <- module$summarize_engagement_session(aligned)
  check_engagement_selections(result, fixture$owner, counts, medians, iqrs)
  audit <- result$session_counts
  stopifnot(nrow(audit) == 1L, audit$mouse == fixture$owner$mouse, audit$session == fixture$owner$session,
            audit$n_attempts == 13L, audit$n_uncoded == 0L, audit$n_no_choice == 0L, audit$n_incomplete == 0L,
            audit$n_manual_reward == 0L, audit$manual_reward_denominator == 13L, audit$manual_reward_fraction == 0,
            audit$n_post_omission == 2L, audit$n_post_reward == 3L, audit$post_omission_minus_reward_s == -1,
            nrow(result$trial_flags) == 0L,
            all(c("mouse", "session", "cur_trial", "reason") %in% names(result$trial_flags)))

  fixture$raw$choice_time <- fixture$raw$start_time + 14 - seq_len(nrow(fixture$raw))
  result <- module$summarize_engagement_session(read_engagement_fixture(module, fixture))
  check_engagement_selections(result, fixture$owner, counts, 14 - medians, iqrs)
  stopifnot(result$session_counts$n_post_omission == 2L, result$session_counts$n_post_reward == 3L,
            result$session_counts$post_omission_minus_reward_s == 1)

  empty <- module$summarize_engagement_session(aligned[FALSE, ])
  stopifnot(nrow(empty$session_selections) == 9L, nrow(empty$session_counts) == 1L,
            all(empty$session_selections$n_timed == 0L), all(is.na(empty$session_selections$median_s)),
            all(is.na(empty$session_selections$iqr_s)), empty$session_counts$manual_reward_denominator == 0L,
            is.na(empty$session_counts$manual_reward_fraction))

  reward_only <- module$summarize_engagement_session(aligned[1:2, ])
  stopifnot(reward_only$session_counts$n_post_reward == 1L, reward_only$session_counts$n_post_omission == 0L,
            is.na(reward_only$session_counts$post_omission_minus_reward_s),
            engagement_selection(reward_only, "after_reward")$median_s == 2,
            is.na(engagement_selection(reward_only, "after_reward")$iqr_s))
  invisible(NULL)
}

# Args: R module and absolute scratch directory. Returns invisible NULL after
# checking uncoded and explicit no-choice attempts, and legacy manual flags.
test_engagement_attempt_types <- function(module, directory) {
  fixture <- engagement_fixture(directory)
  fixture$raw$action[4:6] <- c("None", "no_choice", "no_choice")
  fixture$raw$trial_outcome[4:6] <- c("unknown", "invalid_switch", "manual_reward")
  fixture$raw$reward[4:6] <- c(NA, 0L, 1L)
  fixture$raw$correct[4:6] <- NA_integer_
  fixture$raw$choice_time[4:6] <- NA_real_
  fixture$raw$experimenter_reward_given[6L] <- 1L
  modern <- module$summarize_engagement_session(read_engagement_fixture(module, fixture))
  audit <- modern$session_counts
  stopifnot(audit$n_attempts == 13L, audit$n_uncoded == 1L, audit$n_no_choice == 2L,
            audit$n_manual_reward == 1L, audit$manual_reward_denominator == 13L,
            audit$manual_reward_fraction == 1 / 13, audit$n_incomplete == 0L,
            engagement_selection(modern, "all_choices")$n_timed == 10L,
            nrow(modern$trial_flags) == 0L)

  fixture$raw$trial_outcome <- NULL
  names(fixture$raw)[names(fixture$raw) == "experimenter_reward_given"] <- "give_reward"
  legacy <- module$summarize_engagement_session(read_engagement_fixture(module, fixture))
  stopifnot(identical(modern, legacy))
  invisible(NULL)
}

# Args: R module and absolute scratch directory. Returns invisible NULL after
# checking anchors, excluded predecessors and trial flags for broken choices.
test_engagement_anchors_and_flags <- function(module, directory) {
  fixture <- engagement_fixture(directory)
  fixture$raw <- fixture$raw[1:7, ]
  fixture$detail <- fixture$detail[1:7, ]
  fixture$audit <- fixture$audit[1:2, ]
  fixture$blocks <- fixture$blocks[1L, ]
  fixture$raw$action[4L] <- "None"
  fixture$raw$trial_outcome[4L] <- "unknown"
  fixture$raw$correct[4L] <- fixture$raw$reward[4L] <- NA_integer_
  fixture$raw$choice_time[4L] <- NA_real_
  result <- module$summarize_engagement_session(read_engagement_fixture(module, fixture))
  check_engagement_selections(result, fixture$owner, c(6, 1, 1, 1, 2, 2, 0, 2, 2),
                              c(4, 5, 5, 6, 4, 5, NA, 5, 4),
                              c(3.5, NA, NA, NA, 2, 2, NA, 2, 2))

  invalid_fields <- list(
    list(field = "reward", value = NA_integer_, reason = "reward"),
    list(field = "correct", value = NA_integer_, reason = "correct"),
    list(field = "correct", value = 0L, reason = "correct"),
    list(field = "choice_time", value = NA_real_, reason = "time|latency"),
    list(field = "choice_time", value = fixture$raw$start_time[5L] - 1, reason = "time|latency"),
    list(field = "start_time", value = Inf, reason = "time|latency"),
    list(field = "state", value = NA_character_, reason = "state|context"),
    list(field = "state", value = "right_patch", reason = "state|context")
  )
  for (invalid in invalid_fields) {
    bad <- fixture
    bad$raw[[invalid$field]][5L] <- invalid$value
    result <- module$summarize_engagement_session(read_engagement_fixture(module, bad))
    check_engagement_selections(result, fixture$owner, c(5, 0, 0, 0, 1, 2, 0, 2, 1),
                                c(3, NA, NA, NA, 2, 5, NA, 5, 2),
                                c(4, NA, NA, NA, NA, 2, NA, 2, NA))
    flags <- result$trial_flags
    stopifnot(result$session_counts$n_incomplete == 1L, nrow(flags) == 1L,
              flags$session == fixture$owner$session, flags$mouse == fixture$owner$mouse,
              flags$cur_trial == bad$raw$cur_trial[5L], grepl(invalid$reason, flags$reason))
  }

  bad <- fixture
  bad$raw$trial_outcome[5L] <- "invalid_switch"
  result <- module$summarize_engagement_session(read_engagement_fixture(module, bad))
  stopifnot(result$session_counts$n_incomplete == 1L, result$session_counts$n_no_choice == 0L,
            engagement_selection(result, "all_choices")$n_timed == 5L,
            nrow(result$trial_flags) == 1L, result$trial_flags$cur_trial == bad$raw$cur_trial[5L],
            grepl("outcome|action|choice", result$trial_flags$reason))

  # A valid zero latency at the anchor is retained. Its untimed successor breaks
  # both pairs, and the first-correct following choice stays unavailable.
  fixture$raw$choice_time[5L] <- fixture$raw$start_time[5L]
  fixture$raw$choice_time[6L] <- NA_real_
  result <- module$summarize_engagement_session(read_engagement_fixture(module, fixture))
  check_engagement_selections(result, fixture$owner, c(5, 1, 1, 0, 1, 1, 0, 1, 1),
                              c(2, 0, 0, NA, 2, 3, NA, 3, 2),
                              c(2, NA, NA, NA, NA, NA, NA, NA, NA))
  stopifnot(result$trial_flags$cur_trial == fixture$raw$cur_trial[6L])
  invisible(NULL)
}

implementation <- c("src/Rcode/run_context_switch_engagement.R", "src/Rcode/context_switch_engagement.R")
if (any(!file.exists(implementation))) stop("Missing engagement session implementation.", call. = FALSE)
module <- new.env(parent = globalenv())
for (path in implementation) source(path, local = module)
scratch <- tempfile("context_switch_engagement_session_", tmpdir = "data")
stopifnot(dir.create(scratch))
tryCatch({
  directory <- normalizePath(scratch)
  test_engagement_alignment(module, directory)
  test_engagement_terminal(module, directory)
  test_engagement_session_values(module, directory)
  test_engagement_attempt_types(module, directory)
  test_engagement_anchors_and_flags(module, directory)
}, finally = unlink(scratch, recursive = TRUE))
cat("All engagement session tests passed.\n")
