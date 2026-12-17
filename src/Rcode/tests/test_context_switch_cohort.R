# Acceptance tests for context-switch cohort resolution and frozen TTS inputs.

# Write a synthetic recording in the task layout. Inputs are a scalar root and
# full session ID, eligible block count (NULL omits blocks), original-trial
# availability and an optional folder suffix. Returns character source paths.
write_cohort_recording <- function(root, session, eligible = NULL, trials = TRUE, suffix = "") {
  mouse <- sub("_[0-9]{4}-.*$", "", session)
  date <- gsub("-", "", substr(session, nchar(mouse) + 2L, nchar(mouse) + 11L))
  directory <- file.path(root, mouse, paste0(mouse, "_", date, suffix, "_latent_inference"))
  processed <- file.path(directory, "processed")
  recording <- file.path(directory, "rpi", session)
  stopifnot(dir.create(processed, recursive = TRUE), dir.create(recording, recursive = TRUE))
  writeLines("synthetic recording", file.path(recording, paste0(session, ".log")))
  prefix <- file.path(processed, session)
  paths <- c(block = paste0(prefix, "_block_performance.csv"), trial = paste0(prefix, "_trials.csv"))
  if (trials) {
    # Epoch seconds and unitless original trial and block indices.
    raw <- data.frame(session_ID = session, cur_trial = 0L, cur_block = 0L, state = "right_patch",
                      action = 1L, correct = 1L, reward = 1L, start_time = 1781000000,
                      choice_time = 1781000000.25)
    utils::write.csv(raw, paths[["trial"]], row.names = FALSE)
  }
  if (!is.null(eligible)) {
    # A missing response separates original block indices 0 and 4. Block 4
    # keeps the rewards from original block 2 even though block 2 is excluded.
    block <- seq_len(eligible + 2L) - 1L
    raw <- data.frame(mouse = mouse, session = session, block_ix = 2L * block,
                      block_type = ifelse(block %% 2L, "left_uncued", "right_uncued"),
                      trials_to_correct = c(0L, NA_integer_, seq_len(eligible)),
                      prev_n_rewarded = c(NA_integer_, 3L, 19L, rep(4L, eligible - 1L)))
    utils::write.csv(raw, paths[["block"]], row.names = FALSE)
    writeLines("a derived HMM copy does not establish ownership",
               paste0(prefix, "_exemplar_likelihood_hmm_block_performance.csv"))
  }
  paths
}

# Input: character(1) scratch root. Returns arguments, owner IDs and paths
# for one selection fixture, with no frozen or analysis artifacts.
make_context_switch_cohort_fixture <- function(root) {
  history_only <- "XA801_2026-05-31_233000"
  selected <- c("XA801_2026-06-01_123000", "XA801_2026-06-01_183000", "XB802_2026-06-02_103000")
  write_cohort_recording(root, history_only, trials = FALSE)
  paths <- rbind(write_cohort_recording(root, selected[1L], eligible = 4L, suffix = "_noon"),
                 write_cohort_recording(root, selected[2L], eligible = 5L, suffix = "_evening"),
                 write_cohort_recording(root, selected[3L]))
  unresolved <- file.path(root, "XA801", "XA801_20260603_latent_inference")
  stopifnot(dir.create(unresolved))
  args <- c("--cohort", "synthetic", "--data-root", root, "--mice", "XA801,XB802",
            "--from", "2026-06-01", "--to", "2026-06-02")
  list(args = args, history_only = history_only, selected = selected, paths = paths, unresolved = unresolved)
}

# Force an operation that should fail. Returns its error message as character(1).
cohort_error <- function(expression, pattern) {
  failure <- tryCatch(force(expression), error = identity)
  if (!inherits(failure, "error")) stop("Expected error for ", pattern)
  message <- conditionMessage(failure)
  if (!grepl(pattern, message, ignore.case = TRUE)) stop("Unexpected error: ", message)
  message
}

# Input root is a directory path. Returns its full relative path inventory.
cohort_fixture_inventory <- function(root) {
  list.files(root, all.files = TRUE, recursive = TRUE, include.dirs = TRUE)
}

# Check CLI validation, chronological order before filtering, and the pilot's
# unaltered seed. Inputs: sourced cohort module, fixture and fixture directory.
# Returns invisible NULL. Session positions are one-based, seeds unitless.
test_cohort_request <- function(module, fixture, root) {
  parse <- module$parse_context_switch_rerun_args
  resolve <- module$resolve_context_switch_cohort
  before <- cohort_fixture_inventory(root)
  request <- parse(c(fixture$args, "--preview"))
  stopifnot(isTRUE(request$preview), identical(request$reference, "fitted_primary@1"),
            identical(request$mice, c("XA801", "XB802")))
  cohort_error(parse(c(fixture$args, "--compare", "fitted_iqr_325")), "version|ID@")
  cohort_error(parse(c(fixture$args, "--full", "fitted_iqr_325@1")), "compare")
  cohort_error(parse(c("--render-only", root, "--cohort", "synthetic")), "render-only")
  cohort_error(parse(c("--cohort", "../unsafe", "--data-root", root)), "cohort")
  cohort_error(parse(c("--cohort", "synthetic", "--from", "2026-02-30")), "date|from")

  selected <- resolve(request)
  preview <- module$prepare_context_switch_snapshot(selected)
  stopifnot(is.null(preview$directory), identical(cohort_fixture_inventory(root), before),
            identical(selected$roster$session, fixture$selected),
            identical(as.integer(selected$roster$session_order), c(2L, 3L, 1L)),
            identical(as.integer(selected$roster$seed), 12345:12347),
            fixture$history_only %in% selected$history$session,
            fixture$unresolved %in% selected$unresolved$path,
            all(fixture$selected %in% selected$status$session),
            !preview$cv$feasible, identical(preview$cv$support$session[preview$cv$support$limiting], fixture$selected[3L]))
  pilot <- resolve(parse(c(fixture$args, "--pilot", fixture$selected[2L], "--preview")))
  stopifnot(identical(pilot$roster, selected$roster), identical(pilot$scope$type, "session"),
            identical(pilot$scope$sessions$session, fixture$selected[2L]),
            as.integer(pilot$scope$sessions$seed) == 12346L, pilot$scope$sessions$session_order == 3L)
  narrowed <- resolve(parse(c(fixture$args, "--sessions", fixture$selected[2L], "--preview")))
  stopifnot(identical(narrowed$roster$session, fixture$selected[2L]), narrowed$roster$session_order == 3L)
  invisible(NULL)
}

# Check mandatory source trials across cohort/run/preview modes, plus pilot
# isolation and owner mismatch. Inputs match test_cohort_request(). Returns NULL.
test_cohort_source_integrity <- function(module, fixture, root) {
  parse <- module$parse_context_switch_rerun_args
  resolve <- module$resolve_context_switch_cohort
  paths <- fixture$paths[c(1L, 3L), "trial"]
  hidden <- paste0(paths, ".saved")
  stopifnot(all(file.rename(paths, hidden)))
  tryCatch({
    before <- cohort_fixture_inventory(root)
    for (flags in list(character(), "--preview")) {
      error <- cohort_error(resolve(parse(c(fixture$args, flags))), "trial")
      for (path in unname(paths)) stopifnot(grepl(path, error, fixed = TRUE))
    }
    pilot <- resolve(parse(c(fixture$args, "--pilot", fixture$selected[2L], "--preview")))
    stopifnot(identical(pilot$scope$sessions$session, fixture$selected[2L]),
              identical(cohort_fixture_inventory(root), before))
  }, finally = stopifnot(all(file.rename(hidden, paths))))

  path <- fixture$paths[1L, "block"]
  original <- readLines(path)
  writeLines(sub('^"XA801",', '"wrong_owner",', original), path)
  tryCatch(cohort_error(resolve(parse(c(fixture$args, "--preview"))), "mouse|owner|identity"),
           finally = writeLines(original, path))
  write_cohort_recording(root, fixture$selected[1L], suffix = "_duplicate")
  duplicate <- file.path(root, "XA801", "XA801_20260601_duplicate_latent_inference")
  tryCatch(cohort_error(resolve(parse(c(fixture$args, "--preview"))), "duplicate|ambiguous"),
           finally = unlink(duplicate, recursive = TRUE))

  # A legacy spelling can name a byte-identical copy of the canonical log.
  session <- fixture$selected[1L]
  recordings <- file.path(dirname(dirname(path)), "rpi")
  alias <- sub("^XA801", "XA0801", session)
  alias_dir <- file.path(recordings, alias)
  canonical_log <- file.path(recordings, session, paste0(session, ".log"))
  alias_log <- file.path(alias_dir, paste0(alias, ".log"))
  stopifnot(dir.create(alias_dir), file.copy(canonical_log, alias_log))
  tryCatch({
    resolved <- resolve(parse(c(fixture$args, "--preview")))
    stopifnot(identical(resolved$roster$session, fixture$selected),
              identical(resolved$roster$recording[1L], canonical_log))
    writeLines("a different recording", alias_log)
    cohort_error(resolve(parse(c(fixture$args, "--preview"))), "ownership")
  }, finally = unlink(alias_dir, recursive = TRUE))
  invisible(NULL)
}

# Check fold keys, original predecessor, CV support and immutable snapshots.
# Inputs match test_cohort_request(). Returns invisible NULL. Folds are
# session-local labels, TTS in choices and predecessors in rewarded trials.
test_cohort_snapshots <- function(module, fixture, root) {
  parse <- module$parse_context_switch_rerun_args
  resolve <- module$resolve_context_switch_cohort
  prepare <- module$prepare_context_switch_snapshot
  publish <- module$publish_context_switch_snapshot
  original <- resolve(parse(fixture$args))
  first <- prepare(original)
  cohort <- module$read_tts_cv_cohort(first$directory)
  folds <- utils::read.csv(file.path(first$directory, "cv_folds.csv"))
  joined <- module$join_criterion_saved_folds(cohort, folds)
  four <- fixture$selected[1L]
  five <- fixture$selected[2L]
  stopifnot(all(is.na(joined$fold_id[joined$session == four])),
            identical(as.integer(joined$fold_id[joined$session == five]), module$make_block_cv_folds(5L, 12346L)),
            all(joined$nrew[joined$block_ix == 4L] == 19L), !first$cv$feasible,
            identical(first$cv$support$session[first$cv$support$limiting], fixture$selected[3L]))
  files <- list.files(first$directory, full.names = TRUE, recursive = TRUE)
  old_hashes <- tools::md5sum(files)
  publish(original, first)
  replay_args <- c("--cohort", "synthetic", "--data-root", root)

  # The required trial gate still applies after a snapshot marks the cohort current.
  path <- fixture$paths[3L, "trial"]
  stopifnot(file.rename(path, paste0(path, ".saved")))
  tryCatch({
    for (flags in list(character(), "--preview")) {
      error <- cohort_error(resolve(parse(c(replay_args, flags))), "trial")
      stopifnot(grepl(path, error, fixed = TRUE))
    }
    archive <- file.path(first$directory, "trials", basename(path))
    stopifnot(dir.create(dirname(archive)), file.copy(paste0(path, ".saved"), archive))
    recovered <- resolve(parse(c(replay_args, "--preview")))
    recovered_owner <- recovered$scope$sessions$session == fixture$selected[3L]
    stopifnot(identical(recovered$scope$sessions$trial_csv[recovered_owner], archive),
              identical(prepare(recovered)$directory, first$directory))
    cat("changed archive\n", file = archive, append = TRUE)
    cohort_error(resolve(parse(c(replay_args, "--preview"))), "trial")
  }, finally = stopifnot(file.rename(paste0(path, ".saved"), path)))

  early <- "XA801_2026-05-30_233000"
  write_cohort_recording(root, early, trials = FALSE)
  saved <- prepare(resolve(parse(replay_args)))
  stopifnot(identical(saved$directory, first$directory), identical(saved$roster_sha256, first$roster_sha256),
            identical(resolve(parse(replay_args))$roster, original$roster))
  cohort_error(resolve(parse(c(replay_args, "--sessions", five))), "refresh|conflict")

  path <- fixture$paths[2L, "trial"]
  old_trial <- readLines(path)
  revised <- utils::read.csv(path)
  revised$choice_time <- revised$choice_time + 0.1
  utils::write.csv(revised, path, row.names = FALSE)
  error <- cohort_error(prepare(resolve(parse(replay_args))), "digest|hash|changed|differ")
  stopifnot(grepl(five, error, fixed = TRUE))
  refreshed <- resolve(parse(c(fixture$args, "--refresh")))
  second <- prepare(refreshed)
  stopifnot(!identical(second$directory, first$directory), identical(second$roster_sha256, first$roster_sha256),
            identical(as.integer(refreshed$roster$session_order), c(3L, 4L, 1L)),
            five %in% second$changes$session[second$changes$change == "changed"],
            identical(old_hashes, tools::md5sum(files)))
  publish(refreshed, second)
  writeLines(old_trial, path)
  # Explicit replay uses the old rank and leaves the newer snapshot current.
  old_request <- resolve(parse(c(replay_args, "--snapshot", first$directory)))
  stopifnot(identical(old_request$roster, original$roster))
  publish(old_request, prepare(old_request))
  utils::write.csv(revised, path, row.names = FALSE)
  stopifnot(identical(prepare(resolve(parse(replay_args)))$directory, second$directory))
  invisible(NULL)
}

implementation <- "src/Rcode/context_switch_cohort.R"
scratch <- tempfile("context switch cohort ", tmpdir = ".cache")
stopifnot(dir.create(scratch))
scratch <- normalizePath(scratch)
tryCatch({
  fixture <- make_context_switch_cohort_fixture(scratch)
  baseline <- new.env(parent = globalenv())
  source("src/Rcode/run_tts_batch.R", local = baseline)
  for (index in 1:2) {
    raw <- utils::read.csv(fixture$paths[index, "block"])
    stopifnot(nrow(baseline$prepare_tts_blocks(raw)$blocks) == index + 3L)
  }
  if (!file.exists(implementation)) stop("Missing context-switch cohort resolver and snapshot implementation.", call. = FALSE)
  module <- new.env(parent = globalenv())
  source(implementation, local = module)
  test_cohort_request(module, fixture, scratch)
  test_cohort_source_integrity(module, fixture, scratch)
  test_cohort_snapshots(module, fixture, scratch)
}, finally = unlink(scratch, recursive = TRUE))
cat("All context-switch cohort tests passed.\n")
