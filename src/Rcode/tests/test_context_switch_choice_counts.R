# Test collection and repair of whole-session choice counts from saved files.

# Args: parent writable fixture directory. Returns one-row roster and two CSV
# prefixes. Choice indices and counts are dimensionless. No behavioral fits.
make_choice_count_fixture <- function(parent) {
  id <- "CT999_2026-06-09_143852"
  roster <- data.frame(mouse = "CT999", session = id,
                       input_csv = file.path(parent, paste0(id, "_block_performance.csv")))
  persistence <- file.path(parent, paste0(id, "_switch_persistence"))
  accuracy <- file.path(parent, paste0(id, "_post_first_correct_accuracy"))
  p <- data.frame(switch_group = c(rep("combined", 5), rep("L_to_R", 5), "R_to_L"),
                  choice_trial_after_switch = c(1:5, 1:5, 1),
                  n_blocks = c(2, rep(1, 10)), n_stay = c(rep(1, 4), 0, rep(1, 4), 0, 0))
  a <- data.frame(correct_group = c(rep("combined", 6), rep("left", 6), rep("right", 4)),
                  choice_trial_after_first_correct = c(0:5, 0:5, 0:3),
                  n_blocks = c(rep(2, 4), 1, 1, rep(1, 10)), n_correct = c(2, 1, 1, 2, 1, 0,
                    1, 1, 0, 1, 1, 0, 1, 0, 1, 1))
  detail <- data.frame(block_ix = c(rep(1L, 6), rep(2L, 4)),
                       correct_side = c(rep("left", 6), rep("right", 4)),
                       choice_trial_after_first_correct = c(0:5, 0:3),
                       correct = c(TRUE, TRUE, FALSE, TRUE, TRUE, FALSE, TRUE, FALSE, TRUE, TRUE),
                       include_trial_in_session_metric = TRUE)
  list(roster = roster, persistence = persistence, accuracy = accuracy, p = p, a = a, detail = detail)
}

# Args: collected count table and integer choice indices. Returns combined
# accuracy rows in requested position order, with integer counts and reason.
combined_accuracy <- function(counts, positions = 0:4) {
  out <- counts[counts$outcome == "post_first_correct_accuracy" & counts$stratum == "combined", ]
  out[match(positions, out$position), ]
}

# Args: expression and case-insensitive pattern. Returns NULL or fails the test.
expect_choice_count_error <- function(expression, pattern) {
  error <- tryCatch(force(expression), error = identity)
  stopifnot(inherits(error, "error"), grepl(pattern, conditionMessage(error), ignore.case = TRUE))
}

# Args: a sourceable R module environment and scratch path. Returns NULL after
# checking exact keys, missing values, the saved-detail CLI and cache provenance.
test_choice_counts <- function(module, scratch) {
  f <- make_choice_count_fixture(scratch)
  collect <- module$collect_choice_counts
  accuracy_summary <- paste0(f$accuracy, "_summary.csv")
  accuracy_detail <- paste0(f$accuracy, "_trials.csv")
  persistence_summary <- paste0(f$persistence, "_summary.csv")
  utils::write.csv(f$p, persistence_summary, row.names = FALSE)
  utils::write.csv(f$a, accuracy_summary, row.names = FALSE)
  utils::write.csv(f$detail, accuracy_detail, row.names = FALSE)
  initial <- collect(f$roster)
  counts <- initial$counts
  stopifnot(nrow(counts) == 27L,
            !anyDuplicated(counts[c("mouse", "session", "outcome", "stratum", "position")]),
            all(combined_accuracy(counts)$blocks == c(2, 2, 2, 2, 1)),
            all(counts$blocks[counts$outcome == "switch_persistence" & counts$stratum == "combined"] == c(2, 1, 1, 1)))
  stopifnot(nrow(initial$manifest) == 2L, identical(initial, collect(f$roster, cached = initial)))

  # Count reads to distinguish actual cache reuse from identical recomputation.
  collect_one <- module$collect_one_choice_summary
  reads <- 0L
  module$collect_one_choice_summary <- function(entry) {
    reads <<- reads + 1L
    collect_one(entry)
  }
  on.exit(module$collect_one_choice_summary <- collect_one, add = TRUE)
  stopifnot(identical(initial, collect(f$roster, cached = initial)), reads == 0L)
  stale <- initial
  stale$identity$version <- "older-collector"
  stopifnot(identical(initial, collect(f$roster, cached = stale)), reads == 2L)
  fresh_roster <- collect(f$roster, cached = initial, roster_sha256 = "new-roster-digest")
  stopifnot(reads == 4L, identical(fresh_roster$counts, initial$counts))
  second <- transform(f$roster, session = "CT999_2026-06-10_143852")
  scope <- collect(rbind(f$roster, second), cached = initial)
  stopifnot(reads == 8L, nrow(scope$counts) == 54L)

  # Verify a true internal gap and a short summary against matching detail.
  for (rows in list(f$a$choice_trial_after_first_correct != 4,
                    f$a$choice_trial_after_first_correct <= 3, rep(FALSE, nrow(f$a)))) {
    utils::write.csv(f$a[rows, ], accuracy_summary, row.names = FALSE)
    recovered <- collect(f$roster, cached = initial)
    fourth <- combined_accuracy(recovered$counts, 4)
    stopifnot(fourth$successes == 1L, fourth$blocks == 1L,
              fourth$source_status == "verified_detail", !identical(initial$manifest, recovered$manifest))
  }

  utils::write.csv(f$a[f$a$choice_trial_after_first_correct <= 3, ], accuracy_summary, row.names = FALSE)
  utils::write.csv(f$detail[f$detail$choice_trial_after_first_correct <= 3, ], accuracy_detail, row.names = FALSE)
  tail <- collect(f$roster, cached = recovered)
  stopifnot(combined_accuracy(tail$counts, 4)$blocks == 0L,
            combined_accuracy(tail$counts, 4)$source_status == "verified_detail")
  unlink(accuracy_detail)
  unresolved <- collect(f$roster, cached = tail)
  stopifnot(is.na(combined_accuracy(unresolved$counts, 4)$blocks),
            identical(combined_accuracy(unresolved$counts, 0:3)$blocks, rep(2L, 4L)))

  # Reappearance of detail invalidates the unavailable cache. A different
  # count at an overlapping position establishes that this detail cannot repair it.
  mismatch <- f$detail
  mismatch$correct[2L] <- FALSE
  utils::write.csv(mismatch, accuracy_detail, row.names = FALSE)
  disputed <- collect(f$roster, cached = unresolved)
  stopifnot(is.na(combined_accuracy(disputed$counts, 4)$blocks),
            combined_accuracy(disputed$counts, 1)$successes == 1L)
  utils::write.csv(f$detail, accuracy_detail, row.names = FALSE)
  stopifnot(combined_accuracy(collect(f$roster, cached = disputed)$counts, 4)$blocks == 1L)

  # Directional totals can agree while the first-correct anchor is invalid.
  wrong_anchor <- f$a
  wrong_anchor$n_correct[wrong_anchor$choice_trial_after_first_correct == 0L] <- c(1L, 0L, 1L)
  utils::write.csv(wrong_anchor, accuracy_summary, row.names = FALSE)
  anchor <- combined_accuracy(collect(f$roster)$counts, 0)
  stopifnot(anchor$successes == 2L, anchor$blocks == 2L, anchor$source_status == "verified_detail")
  invalid_detail <- f$detail
  invalid_detail$correct[1L] <- FALSE
  utils::write.csv(invalid_detail, accuracy_detail, row.names = FALSE)
  anchor <- combined_accuracy(collect(f$roster)$counts, 0)
  stopifnot(is.na(anchor$successes), anchor$source_status == "unavailable")

  utils::write.csv(rbind(f$a, f$a[1L, ]), accuracy_summary, row.names = FALSE)
  expect_choice_count_error(collect(f$roster), "duplicate")
  unlink(accuracy_summary)
  missing <- combined_accuracy(collect(f$roster)$counts)
  stopifnot(all(is.na(missing$blocks)), all(is.na(missing$successes)), all(missing$source_status == "unavailable"))
  utils::write.csv(f$p[FALSE, ], persistence_summary, row.names = FALSE)
  p <- subset(collect(f$roster)$counts, outcome == "switch_persistence")
  stopifnot(nrow(p) == 12L, all(p$blocks == 0L), all(p$successes == 0L))
}

# Args: collector module and writable scratch directory. Uses four distinct,
# resolved paths and checks their dimensionless counts, hashes and cache reuse.
test_resolved_choice_paths <- function(module, scratch) {
  destination <- file.path(scratch, "versioned choices")
  stopifnot(dir.create(destination))
  f <- make_choice_count_fixture(scratch)
  roster <- transform(f$roster, persistence_summary = file.path(destination, "p-summary.csv"),
                      persistence_detail = file.path(destination, "p-trials.csv"),
                      accuracy_summary = file.path(destination, "a-summary.csv"),
                      accuracy_detail = file.path(destination, "a-trials.csv"))
  utils::write.csv(f$p, roster$persistence_summary, row.names = FALSE)
  utils::write.csv(f$a[f$a$choice_trial_after_first_correct <= 3, ], roster$accuracy_summary, row.names = FALSE)
  utils::write.csv(f$detail, roster$accuracy_detail, row.names = FALSE)

  result <- module$collect_choice_counts(roster)
  manifest <- result$manifest
  stopifnot(identical(manifest$summary_path, c(roster$persistence_summary, roster$accuracy_summary)),
            identical(manifest$detail_path, c(roster$persistence_detail, roster$accuracy_detail)),
            combined_accuracy(result$counts, 4)$source_status == "verified_detail",
            combined_accuracy(result$counts, 4)$successes == 1L,
            identical(result, module$collect_choice_counts(roster, cached = result)))
  unlink(roster$accuracy_detail)
  changed <- module$collect_choice_counts(roster, cached = result)
  stopifnot(combined_accuracy(changed$counts, 4)$source_status == "unavailable",
            is.na(combined_accuracy(changed$counts, 4)$blocks))
}

implementation <- "src/Rcode/context_switch_choice_counts.R"
if (!file.exists(implementation)) stop("Missing choice count collector implementation.", call. = FALSE)
module <- new.env(parent = globalenv())
source(implementation, local = module)
scratch <- tempfile("context_switch_counts_", tmpdir = ".cache")
dir.create(scratch)
tryCatch({
  test_choice_counts(module, normalizePath(scratch))
  test_resolved_choice_paths(module, normalizePath(scratch))
}, finally = unlink(scratch, recursive = TRUE))
cat("All choice count collection and verification tests passed.\n")
