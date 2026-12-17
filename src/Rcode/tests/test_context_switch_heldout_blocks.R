# Test frozen block identities, split boundaries and trial count reconstruction.

# Input: sorted original integer block indices and ineligible row positions.
# Returns one synthetic audit row per original block for a single session.
heldout_audit_fixture <- function(block_ix, excluded = 1L) {
  audit <- data.frame(mouse = "CT999", session = "CT999_2026-06-09_143852", block_ix = block_ix)
  audit$row_id <- with(audit, paste(mouse, session, block_ix, sep = "::"))
  audit$is_first_block <- seq_along(block_ix) == 1L
  audit$included <- !(seq_along(block_ix) %in% excluded)
  audit$exclusion_reason <- ifelse(audit$is_first_block, "first_block",
                                   ifelse(audit$included, "", "invalid_tts"))
  audit
}

# Inputs: assignment table, design string and fold integer. Returns that split
# in original block order, with both shared and held-out rows.
ordered_heldout_split <- function(assignments, design, fold) {
  split <- assignments[assignments$design == design & assignments$fold == fold, ]
  split[order(split$block_ix), ]
}

# Inputs: block module with assign_heldout_blocks(). Verifies dimensionless
# indices, assignments and exclusions for three designs. Returns NULL.
test_heldout_assignment <- function(module) {
  audit <- heldout_audit_fixture(101:160)
  assignments <- module$assign_heldout_blocks(audit)
  second <- ordered_heldout_split(assignments, "five_fold", 2L)
  stopifnot(identical(second$row_id, audit$row_id),
            identical(second$predecessor_row_id, c(NA_character_, head(audit$row_id, -1L))),
            identical(which(second$portion == "heldout"), 13:24),
            identical(which(second$fit_eligible), c(2:12, 26:60)),
            second$portion[25L] == "shared", nzchar(second$fit_exclusion_reason[25L]))

  # Odd length, sparse original indices and shuffled input still use original order.
  audit <- heldout_audit_fixture(2L * (0:12), c(1L, 5L, 6L))
  assignments <- module$assign_heldout_blocks(audit[c(13:8, 1:7), ])
  keys <- c("mouse", "session", "row_id", "block_ix", "design", "fold")
  stopifnot(nrow(assignments) == 16L * nrow(audit),
            !anyDuplicated(assignments[keys]), setequal(assignments$portion, c("shared", "heldout")))
  expected <- list(five_fold = rep(1:5, c(2, 3, 2, 3, 3)),
                   ten_fold = rep(1:10, c(1, 1, 1, 2, 1, 1, 2, 1, 1, 2)),
                   chronological = c(rep(0L, 6L), rep(1L, 7L)))
  for (design in names(expected)) {
    fold_values <- expected[[design]]
    for (fold in unique(fold_values[fold_values > 0L])) {
      split <- ordered_heldout_split(assignments, design, fold)
      held <- fold_values == fold
      after_held <- c(FALSE, head(held, -1L))
      stopifnot(identical(as.list(split[keys[1:4]]), as.list(audit[keys[1:4]])),
                identical(split$portion == "heldout", held),
                identical(split$fit_eligible, audit$included & !held & !after_held),
                identical(split$predecessor_row_id, c(NA_character_, head(audit$row_id, -1L))))
    }
  }
  # Position six is both an ineligible TTS block and the successor of fold two.
  second <- ordered_heldout_split(assignments, "five_fold", 2L)
  stopifnot(second$portion[6L] == "shared", !second$fit_eligible[6L], second$fit_eligible[7L])
  expect_heldout_error(module$assign_heldout_blocks(rbind(audit, audit[2L, ])))
}

# Inputs: one audit and a vector of original row positions. Returns trial
# identity keys. A deliberately uninformative trial_cur_block is not a key.
heldout_trial_keys <- function(audit, positions) {
  keys <- audit[positions, c("mouse", "session", "block_ix")]
  keys$trial_cur_block <- 1L
  keys
}

# Returns synthetic audit/eligible TTS and the two producer-shaped trial
# tables. TTS uses choices, nrew previous rewarded trials; positions are counts.
heldout_choice_fixture <- function() {
  audit <- heldout_audit_fixture(2L * (0:12), c(1L, 5L, 6L))
  sides <- c("left", "right", "left", "left", "right", "right", "left",
             "right", "right", "left", "left", "left", "left")
  blocks <- transform(audit, tts = seq_len(nrow(audit)) %% 4L,
                      nrew = seq_len(nrow(audit)) + 20L, side = factor(sides))
  blocks <- blocks[blocks$included, ]

  changed <- c(2L, 2L, 2L, 3L, 5L, 5L, 5L, 7L, 8L, 10L)
  persistence <- transform(heldout_trial_keys(audit, changed),
    previous_context_side = sides[changed - 1L], current_context_side = sides[changed],
    switch_direction = ifelse(sides[changed] == "right", "L_to_R", "R_to_L"),
    choice_trial_after_switch = c("1", "2", "3", "1", "1", "2", "3", "None", "1", "None"),
    stay = c("True", "False", "False", "False", "True", "True", "False", "None", "False", "None"))
  persistence$include_block_in_session_metric <- !(changed %in% c(7L, 10L))
  persistence$include_trial_in_session_metric <- ifelse(seq_along(changed) %in% c(3L, 8L, 10L), "False", "True")
  persistence$exclusion_reason <- ifelse(persistence$include_block_in_session_metric, "", "no_choice_before_switch")

  positions <- c(1L, 1L, 2L, 2L, 2L, 3:7, 7L, 8:13)
  accuracy <- transform(heldout_trial_keys(audit, positions),
    correct_side = sides[positions],
    choice_trial_after_first_correct = c("0", "1", "0", "None", "1", "0", "None",
                                         "0", "None", "0", "1", "0", rep("None", 5L)),
    correct = c("True", "False", "True", "None", "True", "True", "None", "True", "None",
                "True", "False", "True", rep("None", 5L)))
  accuracy$include_block_in_session_metric <- positions %in% c(1L, 2L, 3L, 5L, 7L, 8L)
  accuracy$include_trial_in_session_metric <- accuracy$correct != "None"
  accuracy$exclusion_reason <- ifelse(accuracy$include_block_in_session_metric, "", "no_first_correct_choice")
  list(audit = audit, blocks = blocks, persistence = persistence, accuracy = accuracy)
}

# Input: one audited session. Returns the 27 reference cells with independently
# enumerated dimensionless successes and block counts in canonical strata.
heldout_reference_fixture <- function(audit) {
  persistence <- expand.grid(position = 1:4, stratum = c("combined", "L_to_R", "R_to_L"),
                             stringsAsFactors = FALSE)
  persistence$outcome <- "switch_persistence"
  persistence$successes <- c(2L, 1L, 0L, 0L, 2L, 1L, rep(0L, 6L))
  persistence$blocks <- c(4L, 2L, 1L, 0L, 3L, 2L, 1L, 0L, 1L, 0L, 0L, 0L)
  accuracy <- expand.grid(position = 0:4, stratum = c("combined", "left", "right"),
                          stringsAsFactors = FALSE)
  accuracy$outcome <- "post_first_correct_accuracy"
  accuracy$successes <- c(6L, 1L, 0L, 0L, 0L, 3L, 0L, 0L, 0L, 0L, 3L, 1L, 0L, 0L, 0L)
  accuracy$blocks <- c(6L, 3L, 0L, 0L, 0L, 3L, 2L, 0L, 0L, 0L, 3L, 1L, 0L, 0L, 0L)
  transform(rbind(persistence, accuracy), mouse = audit$mouse[1L], session = audit$session[1L])
}

# Input: an R expression expected to fail integrity checks. Returns NULL.
expect_heldout_error <- function(expression) {
  stopifnot(inherits(tryCatch(force(expression), error = identity), "error"))
}

# Input: block module with prepare/count APIs. Checks row identity, original
# reward history, both outcomes and complete verified grids. Returns NULL.
test_heldout_choice_counts <- function(module) {
  f <- heldout_choice_fixture()
  assignments <- module$assign_heldout_blocks(f$audit)
  prepare <- module$prepare_block_choices
  prepared <- prepare(f$audit, f$blocks, f$persistence[10:1, ], f$accuracy[17:1, ])
  stopifnot(setequal(prepared$block_evidence$row_id, f$audit$row_id),
            all(prepared$choices$row_id %in% f$audit$row_id),
            any(prepared$choices$row_id == f$audit$row_id[1L]),
            sum(prepared$choices$row_id == f$audit$row_id[5L]) == 4L,
            !anyDuplicated(prepared$choices[c("row_id", "outcome", "position")]))
  train <- ordered_heldout_split(assignments, "five_fold", 3L)
  row <- train$row_id[train$fit_eligible & train$block_ix == f$audit$block_ix[9L]]
  next_row <- train$row_id[train$fit_eligible & train$block_ix == f$audit$block_ix[10L]]
  # Fold three holds out positions 6 and 7; position 8 is removed from fitting only.
  # Position 9 still uses the reward from original position 8.
  stopifnot(!train$fit_eligible[8L], identical(train$portion[8L], "shared"),
            identical(f$blocks$nrew[match(c(row, next_row), f$blocks$row_id)], c(29L, 30L)))

  reference <- heldout_reference_fixture(f$audit)
  count <- module$count_split_choices
  counts <- count(assignments, prepared, reference[27:1, ])
  keys <- c("mouse", "session", "outcome", "stratum", "position")
  stopifnot(nrow(counts) == 16L * 2L * 27L,
            !anyDuplicated(counts[c("design", "fold", "portion", keys)]),
            all(counts$successes <= counts$blocks), all(counts$successes >= 0L))
  for (rows in split(seq_len(nrow(counts)), list(counts$design, counts$fold), drop = TRUE)) {
    totals <- aggregate(counts[rows, c("successes", "blocks")], counts[rows, keys], sum)
    index <- match(do.call(paste, totals[keys]), do.call(paste, reference[keys]))
    stopifnot(nrow(totals) == 27L, all(totals$successes == reference$successes[index]),
              all(totals$blocks == reference$blocks[index]))
  }
  chronological <- subset(counts, design == "chronological" & stratum == "combined")
  p1 <- subset(chronological, outcome == "switch_persistence" & position == 1L)
  a0 <- subset(chronological, outcome == "post_first_correct_accuracy" & position == 0L)
  stopifnot(all(p1$blocks[match(c("shared", "heldout"), p1$portion)] == c(3L, 1L)),
            all(p1$successes[match(c("shared", "heldout"), p1$portion)] == c(2L, 0L)),
            all(a0$blocks[match(c("shared", "heldout"), a0$portion)] == c(4L, 2L)),
            all(a0$successes == a0$blocks), all(chronological$blocks[chronological$position == 4L] == 0L))
  expect_heldout_error(count(assignments, prepared, reference[-1L, ]))
  reference$successes[c(1L, 5L)] <- 1L
  expect_heldout_error(count(assignments, prepared, reference))
}

# Input: block module. Verifies integrity checks before filtering and counting.
# Mutations keep counts intact where possible. Returns NULL.
test_heldout_detail_integrity <- function(module) {
  f <- heldout_choice_fixture()
  prepare <- function(persistence = f$persistence, accuracy = f$accuracy, blocks = f$blocks,
                      allow_extra_terminal = FALSE) {
    module$prepare_block_choices(f$audit, blocks, persistence, accuracy,
                                 allow_extra_terminal = allow_extra_terminal)
  }
  expect_heldout_error(prepare(persistence = NULL))
  expect_heldout_error(prepare(accuracy = NULL))
  expect_heldout_error(prepare(persistence = rbind(f$persistence, f$persistence[1L, ])))
  expect_heldout_error(prepare(accuracy = rbind(f$accuracy, f$accuracy[1L, ])))
  expect_heldout_error(prepare(persistence = subset(f$persistence, block_ix != f$audit$block_ix[7L])))
  expect_heldout_error(prepare(accuracy = subset(f$accuracy, block_ix != f$audit$block_ix[4L])))

  for (field in c("previous_context_side", "current_context_side", "switch_direction")) {
    wrong <- f$persistence
    # The altered, wholly excluded block never contributes to the totals.
    wrong[8L, field] <- c(previous_context_side = "left", current_context_side = "right",
                          switch_direction = "L_to_R")[[field]]
    expect_heldout_error(prepare(persistence = wrong))
  }
  wrong <- f$accuracy
  wrong$correct_side[4L] <- "left"
  expect_heldout_error(prepare(accuracy = wrong))
  wrong <- f$blocks
  wrong$side[1L] <- "left"
  expect_heldout_error(prepare(blocks = wrong))
  wrong <- f$accuracy
  wrong$session[1L] <- "CT999_2026-06-10_143852"
  expect_heldout_error(prepare(accuracy = wrong))
  wrong <- f$persistence
  wrong$block_ix[1L] <- 3L
  expect_heldout_error(prepare(persistence = wrong))

  # A declared terminal exception must be excluded from both outcomes.
  extra_p <- transform(f$persistence[8L, ], block_ix = 26L, previous_context_side = "left",
                       current_context_side = "right", switch_direction = "L_to_R")
  extra_a <- transform(tail(f$accuracy, 1L), block_ix = 26L, correct_side = "right")
  a <- rbind(f$accuracy, extra_a)
  p <- rbind(f$persistence, extra_p)
  expect_heldout_error(prepare(p, a))
  permitted <- prepare(p, a, allow_extra_terminal = TRUE)
  stopifnot(any(permitted$block_evidence$block_ix == 26L), !any(permitted$choices$block_ix == 26L))
  a[nrow(a), c("include_trial_in_session_metric", "include_block_in_session_metric")] <- TRUE
  a$choice_trial_after_first_correct[nrow(a)] <- "0"
  a$correct[nrow(a)] <- "True"
  expect_heldout_error(prepare(p, a, allow_extra_terminal = TRUE))
}

# Input: held-out block module. Verifies independently missing detail and the
# explicit original/raw block mapping fallback. All counts are dimensionless.
test_heldout_partial_outcomes <- function(module) {
  f <- heldout_choice_fixture()
  assignments <- module$assign_heldout_blocks(f$audit)
  reference <- heldout_reference_fixture(f$audit)
  complete <- module$count_split_choices(assignments,
    module$prepare_block_choices(f$audit, f$blocks, f$persistence, f$accuracy), reference)
  prepare <- function(persistence, accuracy, mapping = NULL) {
    prepared <- module$prepare_block_choices(f$audit, f$blocks, persistence, accuracy,
                                            block_mapping = mapping, allow_missing = TRUE)
    module$count_split_choices(assignments, prepared, reference)
  }
  compare <- function(counts, available, missing) {
    known <- counts$outcome %in% available
    unknown <- counts$outcome %in% missing
    stopifnot(nrow(counts) == nrow(complete),
              identical(counts$successes[known], complete$successes[known]),
              identical(counts$blocks[known], complete$blocks[known]),
              all(counts$unavailable_reason[known] == ""),
              all(is.na(counts$successes[unknown])), all(is.na(counts$blocks[unknown])),
              all(!is.na(counts$unavailable_reason[unknown]) & nzchar(counts$unavailable_reason[unknown])))
  }
  persistence <- "switch_persistence"
  accuracy <- "post_first_correct_accuracy"
  only_accuracy <- prepare(NULL, f$accuracy)
  compare(only_accuracy, accuracy, persistence)
  stopifnot(any(only_accuracy$blocks[only_accuracy$outcome == accuracy] == 0L),
            any(only_accuracy$successes[only_accuracy$outcome == accuracy] == 0L &
                only_accuracy$blocks[only_accuracy$outcome == accuracy] > 0L))
  compare(prepare(f$persistence, NULL), character(), c(accuracy, persistence))

  # Construct a separate original-to-raw block crosswalk with sides for
  # every original block, including those excluded from fitting.
  mapping <- f$audit[c("mouse", "session", "block_ix")]
  mapping$trial_cur_block <- seq_len(nrow(mapping)) * 3L
  mapping$correct_side <- c("left", "right", "left", "left", "right", "right",
                            "left", "right", "right", "left", "left", "left", "left")
  detail <- f$persistence
  detail$trial_cur_block <- mapping$trial_cur_block[match(detail$block_ix, mapping$block_ix)]
  compare(prepare(detail, NULL, mapping), persistence, accuracy)
  incorrect <- mapping
  incorrect$correct_side[1L] <- "right"
  compare(prepare(detail, NULL, incorrect), character(), c(accuracy, persistence))
  incorrect <- mapping
  incorrect$trial_cur_block[2L] <- 999L
  compare(prepare(detail, NULL, incorrect), character(), c(accuracy, persistence))
  compare(prepare(detail, NULL, mapping[-1L, ]), character(), c(accuracy, persistence))
}

implementation <- "src/Rcode/context_switch_heldout_blocks.R"
if (!file.exists(implementation)) stop("Missing held-out block assignment and count implementation.", call. = FALSE)
module <- new.env(parent = globalenv())
source(implementation, local = module)
test_heldout_assignment(module)
test_heldout_choice_counts(module)
test_heldout_detail_integrity(module)
test_heldout_partial_outcomes(module)
cat("All held-out block assignment and choice count tests passed.\n")
