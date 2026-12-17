# Read frozen reference inputs and publish the held-out review.

# Input: absolute file paths. Returns SHA-256 digests named by those paths.
heldout_path_hashes <- function(paths) {
  if (!length(paths)) return(stats::setNames(character(), character()))
  stats::setNames(unname(tts_cv_sha256("/", sub("^/", "", paths))), paths)
}

# Inputs: completed whole-session comparison directory, full frozen roster,
# frozen roster SHA-256, versioned rule and optional pilot session ID. Returns
# the verified scoped counts, labels, manifest, mouse estimates and input hashes.
# Optional resolved detail path columns in the roster override legacy filenames.
read_heldout_reference <- function(choice_run, roster, roster_sha256, rule, session_id = NULL, resolved_roster = NULL) {
  files <- c("metadata.rds", "choice_counts.rds", "mouse_estimates.rds")
  choice <- read_heldout_reference_marker(choice_run, files, "Whole-session choice reference")
  id <- if (is.data.frame(rule)) rule$rule_id else rule$id
  version <- if (is.data.frame(rule)) rule$rule_version else rule$version
  if (!identical(choice$metadata$roster_sha256, roster_sha256) ||
      !identical(choice$metadata$rule_id, id) || !identical(choice$metadata$rule_version, version)) {
    stop("Whole-session reference roster digest or rule differs from the request.", call. = FALSE)
  }
  owner <- c("mouse", "session")
  scoped <- if (is.null(session_id)) roster else roster[roster$session == session_id, ]
  scoped <- resolve_outcome_roster(scoped, resolved_roster)
  validate_heldout_reference_scope(choice$metadata$scope, roster, "Whole-session choice reference", session_id)
  classification_run <- absolute_tts_cv_path(choice$metadata$classification_run, must_exist = TRUE)
  classification <- read_heldout_reference_marker(classification_run, c("metadata.rds", "labels.rds"), "Classification")
  classification_marker <- file.path(classification_run, "complete.rds")
  if (!identical(classification$metadata$roster_sha256, roster_sha256) ||
      !identical(unname(classification$sha256[classification_marker]), choice$metadata$classification_marker_sha256)) {
    stop("Classification roster digest or completion marker differs from the choice reference.", call. = FALSE)
  }
  definition <- outcome_rule_definition(classification$metadata, id, version)
  if ((is.data.frame(rule) && !identical(as.list(definition), as.list(rule))) ||
      (is.data.frame(choice$metadata$rule) && !identical(as.list(definition), as.list(choice$metadata$rule)))) {
    stop("Classifier and whole-session reference rule definitions disagree.", call. = FALSE)
  }
  validate_heldout_reference_scope(classification$metadata$scope, roster, "Classification", session_id)
  labels <- readRDS(file.path(classification_run, "labels.rds"))
  planned <- heldout_summary_keys(scoped, owner)
  validate_tts_cv_columns(labels, c(owner, "label", "rule_id", "rule_version"), "reference classification labels")
  labels <- labels[labels$rule_id %in% id & labels$rule_version %in% version, ]
  label_owners <- heldout_summary_keys(classification$metadata$scope$sessions, owner)
  if (!setequal(heldout_summary_keys(labels, owner), label_owners) || anyDuplicated(labels[owner])) {
    stop("Reference rule labels do not agree with classifier scope.", call. = FALSE)
  }
  labels <- labels[heldout_summary_keys(labels, owner) %in% planned, ]
  label_keys <- heldout_summary_keys(labels, owner)
  if (anyDuplicated(label_keys) || !setequal(label_keys, planned) ||
      !all(labels$label %in% c(choice_labels, "unavailable"))) {
    stop("Reference classification labels must cover the scoped roster and selected rule.", call. = FALSE)
  }

  collector <- readRDS(file.path(choice_run, "choice_counts.rds"))
  manifest <- collector$manifest
  keys <- c(owner, "outcome")
  validate_tts_cv_columns(manifest, c(keys, "input_csv", "detail_path"), "whole-session choice manifest")
  manifest <- manifest[heldout_summary_keys(manifest, owner) %in% planned, ]
  expected <- merge(scoped[c(owner, "input_csv")], data.frame(outcome = choice_outcomes), by = NULL)
  manifest_keys <- heldout_summary_keys(manifest, keys)
  expected_keys <- heldout_summary_keys(expected, keys)
  if (anyDuplicated(manifest_keys) || !setequal(manifest_keys, expected_keys)) {
    stop("Whole-session choice manifest must cover both outcomes for the scoped roster.", call. = FALSE)
  }
  expected <- expected[match(manifest_keys, expected_keys), ]
  expected_details <- choice_outcome_paths(expected, scoped, "detail")
  if (!identical(manifest$input_csv, expected$input_csv) || !identical(manifest$detail_path, expected_details)) {
    stop("Whole-session trial paths disagree with the frozen session owners and processed paths.", call. = FALSE)
  }
  counts <- collector$counts
  cells <- c("outcome", "stratum", "position")
  count_keys <- c(owner, cells)
  validate_tts_cv_columns(counts, c(count_keys, "successes", "blocks"), "whole-session choice counts")
  counts <- counts[heldout_summary_keys(counts, owner) %in% planned, ]
  expected_counts <- merge(scoped[owner], heldout_count_grid(), by = NULL)
  observed_keys <- heldout_summary_keys(counts, count_keys)
  if (anyDuplicated(observed_keys) ||
      !setequal(observed_keys, heldout_summary_keys(expected_counts, count_keys))) {
    stop("Whole-session choice counts must cover every expected original choice cell.", call. = FALSE)
  }
  list(counts = counts, labels = labels, manifest = manifest, classification_run = classification_run,
       mouse_estimates = readRDS(file.path(choice_run, "mouse_estimates.rds")),
       sha256 = c(choice$sha256, classification$sha256), rule = definition)
}

# Inputs: completed source directory, required relative paths and source label.
# Returns verified metadata and absolute-path SHA-256 values including marker.
read_heldout_reference_marker <- function(directory, files, label) {
  marker_sha <- tts_cv_sha256(directory, "complete.rds")
  marker <- read_choice_completion(directory, files)
  if (is.null(marker)) stop(label, " is incomplete or its recorded source hashes changed.", call. = FALSE)
  metadata <- readRDS(file.path(directory, "metadata.rds"))
  if (!identical(metadata$cache_key, marker$cache_key)) {
    stop(label, " metadata and completion marker disagree.", call. = FALSE)
  }
  sha256 <- c(marker$output_sha256[files], marker_sha)
  list(metadata = metadata, sha256 = stats::setNames(sha256, file.path(directory, names(sha256))))
}

# Inputs: published scope list, full roster, source label and optional pilot ID.
# Returns NULL or rejects a membership or owner mismatch.
validate_heldout_reference_scope <- function(scope, roster, label, session_id = NULL) {
  keys <- c("mouse", "session")
  if (length(scope$type) != 1L || !scope$type %in% c("cohort", if (!is.null(session_id)) "session") ||
      !is.data.frame(scope$sessions) || !all(keys %in% names(scope$sessions))) {
    stop(label, " requires the selected cohort or matching pilot scope.", call. = FALSE)
  }
  if (scope$type == "session") roster <- roster[roster$session == session_id, ]
  observed <- heldout_summary_keys(scope$sessions, keys)
  if (anyDuplicated(observed) || !setequal(observed, heldout_summary_keys(roster, keys))) {
    stop(label, " scope and owners differ from the expected frozen roster.", call. = FALSE)
  }
  invisible(NULL)
}

# Inputs: verified reference, scoped roster, primary rule and logical batch
# flag. Returns archived count/label rows, scoped summaries and ten legacy
# inference rows. Probabilities are proportions and differences are pp.
summarize_heldout_reference <- function(source, roster, rule, verify_whole) {
  id <- if (is.data.frame(rule)) rule$rule_id else rule$id
  version <- if (is.data.frame(rule)) rule$rule_version else rule$version
  counts <- source$counts[source$counts$session %in% roster$session, ]
  labels <- source$labels[source$labels$session %in% roster$session, ]
  summary <- summarize_context_switch_choices(counts, labels, roster, id, version)
  if (verify_whole) {
    fields <- c("mouse", "label", "outcome", "stratum", "position", "measure", "rule_id", "rule_version")
    prior <- source$mouse_estimates
    current <- summary$mouse_estimates
    validate_tts_cv_columns(prior, names(current), "whole-session mouse estimates")
    prior_key <- heldout_summary_keys(prior, fields)
    index <- match(heldout_summary_keys(current, fields), prior_key)
    if (nrow(prior) != nrow(current) || anyDuplicated(prior_key) || anyNA(index) ||
        !isTRUE(all.equal(as.list(prior[index, names(current)]), as.list(current), tolerance = 1e-12))) {
      stop("Whole-session mouse estimates disagree with the verified counts and labels.", call. = FALSE)
    }
  }
  paired <- summary$paired_mouse_estimates
  paired <- paired[paired$stratum == "combined" & paired$measure == "choice_probability" & paired$position %in% 1:4,
                   c("mouse", "outcome", "position", "difference_pp")]
  paired$contrast <- paste0(rep("choice_", nrow(paired)), paired$position, recycle0 = TRUE)
  average <- complete_choice_averages(paired, c("mouse", "outcome"), "difference_pp")
  paired <- rbind(paired, average[names(paired)])
  paired$rule_id <- rep(id, nrow(paired))
  paired$rule_version <- rep(version, nrow(paired))
  c(list(counts = counts, labels = labels), summary,
    list(inference = infer_choice_differences(paired, id, version), mouse_differences = paired))
}

# Inputs: one absolute trial CSV path and its one-row roster owner. Reads the
# rows once and attaches mouse/session. Returns producer columns and keys.
read_heldout_trials <- function(path, owner) {
  trials <- utils::read.csv(path, check.names = FALSE, stringsAsFactors = FALSE, colClasses = c(block_ix = "numeric"))
  if (anyDuplicated(names(trials))) stop("Duplicate trial detail column names in ", path, call. = FALSE)
  for (column in c("mouse", "session")) {
    if (column %in% names(trials) && !all(trials[[column]] %in% owner[[column]])) {
      stop("Trial detail ownership disagrees with the frozen session roster.", call. = FALSE)
    }
    trials[[column]] <- rep(owner[[column]], nrow(trials))
  }
  trials
}

# Inputs: one resolved owner and its frozen audit. Returns one owned ID/side
# row per original block when raw trial block IDs directly match the audit.
# The raw trial file confirms side transitions independently of either
# outcome. Differing ID systems require a separate verified crosswalk.
read_heldout_original_mapping <- function(owner, audit) {
  if (!"trial_csv" %in% names(owner) || !file.exists(owner$trial_csv)) return(NULL)
  raw <- utils::read.csv(owner$trial_csv, check.names = FALSE, stringsAsFactors = FALSE,
                         colClasses = "character", na.strings = c("", "NA", "None"))
  fields <- c("session_ID", "cur_block", "state")
  if (anyDuplicated(names(raw)) || !all(fields %in% names(raw)) ||
      !all(raw$session_ID %in% owner$session)) return(NULL)
  block <- suppressWarnings(as.numeric(raw$cur_block))
  if (!all(is.finite(block)) || !identical(as.numeric(rle(block)$values), sort(as.numeric(audit$block_ix)))) {
    return(NULL)
  }
  state <- tolower(trimws(raw$state))
  state[state %in% c("0", "0.0")] <- "right"
  state[state %in% c("1", "1.0")] <- "left"
  if (!all(state %in% c("left", "right", "left_patch", "right_patch"))) return(NULL)
  unique(data.frame(mouse = owner$mouse, session = owner$session, block_ix = block,
                    trial_cur_block = block, correct_side = as.character(derive_block_side(state))))
}

# Input: validated plan with named consumed input hashes. Returns invisible
# NULL or rejects a changed frozen input, reference artifact or trial detail.
verify_heldout_inputs <- function(plan) {
  detail <- plan$detail_manifest
  if (!identical(heldout_path_hashes(names(plan$input_sha256)), plan$input_sha256) ||
      (!is.null(detail) && !identical(choice_file_digests(detail$detail_path), detail$detail_sha256))) {
    stop("Held-out inputs changed during review. Retry with stable files.", call. = FALSE)
  }
  invisible(NULL)
}

# Input: absolute root path. Returns a newly allocated timestamped directory.
create_heldout_directory <- function(root) {
  dir.create(root, recursive = TRUE, showWarnings = FALSE)
  base <- file.path(root, paste0("context_switch_heldout_", format(Sys.time(), "%Y-%m-%d_%H%M%S",
                                                                tz = "America/New_York")))
  for (index in 0:999) {
    candidate <- paste0(base, if (index > 0L) sprintf("_%03d", index))
    if (dir.create(candidate, showWarnings = FALSE)) return(normalizePath(candidate, mustWork = TRUE))
    if (!dir.exists(candidate)) break
  }
  stop("Could not create a held-out run directory in ", root, call. = FALSE)
}

# Input: absolute cache root. Returns versioned child paths, newest first.
heldout_saved_directories <- function(root) {
  if (!dir.exists(root)) return(character())
  paths <- list.dirs(root, full.names = TRUE, recursive = FALSE)
  pattern <- "^context_switch_heldout_[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{6}(_[0-9]{3})?$"
  rev(sort(paths[grepl(pattern, basename(paths))]))
}

# Inputs: run directory and named repository-relative source SHA-256s. Copies
# the exact source hierarchy into scripts/ for replay. Returns invisible NULL.
snapshot_heldout_sources <- function(directory, hashes) {
  paths <- file.path("scripts", names(hashes))
  for (index in seq_along(paths)) {
    destination <- file.path(directory, paths[index])
    dir.create(dirname(destination), recursive = TRUE, showWarnings = FALSE)
    if (!file.copy(file.path(.heldout_runner_root, names(hashes)[index]), destination)) {
      stop("Could not archive ", names(hashes)[index], call. = FALSE)
    }
  }
  if (!identical(unname(tts_cv_sha256(directory, paths)), unname(hashes))) {
    stop("Archived held-out computation sources changed.", call. = FALSE)
  }
  invisible(NULL)
}

# Input: none. Returns named physical units for the saved result tables.
heldout_units <- function() {
  c(tts = "choices", nrew = "preceding rewarded trials", B = "choices per preceding reward", A = "choices",
    residual_iqr = "choices", mean = "proportion", sd = "proportion", difference_pp = "percentage points")
}

# Input: validated plan. Returns a matching completed directory with verified
# output and session bytes, or NULL when the request must be published again.
find_heldout_review <- function(plan) {
  required <- heldout_review_paths(plan$review_key$source_sha256)
  for (directory in heldout_saved_directories(plan$output_root)) {
    marker <- tryCatch(readRDS(file.path(directory, "complete.rds")), error = function(failure) NULL,
                       warning = function(failure) NULL)
    if (!is.list(marker) || !identical(marker$cache_key[names(plan$review_key)], plan$review_key) ||
        !all(required %in% names(marker$output_sha256)) ||
        is.null(read_choice_completion(directory, names(marker$output_sha256)))) next
    index <- marker$cache_key$session_index
    if (!is.data.frame(index) || !all(c("mouse", "session", "result_path", "result_sha256") %in% names(index))) next
    current <- tryCatch(unname(heldout_path_hashes(index$result_path)), error = function(failure) NULL)
    owners <- plan$session_status[plan$session_status$status == "produced", ]
    if (identical(index$mouse, owners$mouse) && identical(index$session, owners$session) &&
        identical(index$result_sha256, current)) return(directory)
  }
  NULL
}

# Input: named hashes of repository-relative script paths. Returns the exact
# required relative paths in a completed review's output hash manifest.
heldout_review_paths <- function(source_hashes) {
  review <- c("session_index", "session_status", "detail_sources", "split_support", "split_labels", "split_inference",
              "split_mouse_differences", "split_cohort_estimates", "reference_inference", "reference_labels",
              "reference_cohort_estimates")
  c("tables.rds", "metadata.rds", "run.log", "SUMMARY.md", paste0(review, ".csv"),
    file.path("scripts", names(source_hashes)))
}

# Inputs: new directory, validated plan, canonical review tables and elapsed
# clock start. Writes full-precision RDS, review CSVs, summary and final marker.
publish_heldout_review <- function(directory, plan, tables, started) {
  key <- c(plan$review_key, list(session_index = tables$session_index))
  elapsed <- proc.time()[["elapsed"]] - started
  metadata <- list(generator = "run_context_switch_heldout", version = key$fit$version, r_version = key$fit$r_version,
                   glmnet_version = key$fit$glmnet_version, scope = plan$scope, cohort_dir = plan$cohort_dir,
                   choice_run = plan$choice_run, classification_run = plan$classification_run,
                   rule_id = plan$rule$rule_id, rule_version = plan$rule$rule_version, rule = plan$rule,
                   historical = plan$historical,
                   roster_sha256 = key$fit$frozen_sha256[["session_paths.csv"]],
                   frozen_sha256 = key$fit$frozen_sha256, input_sha256 = plan$input_sha256,
                   fit_settings = plan$fit_settings, seeds = key$seeds, workers = plan$workers,
                   detail_manifest = plan$detail_manifest, units = heldout_units(),
                   inference_methods = choice_inference_methods(), family_size = 5L,
                   signed_rank_zero_tolerance_pp = 1e-12, sign_tie_tolerance_pp = 1e-12,
                   elapsed_seconds = elapsed, cache_key = key)
  review <- list(session_index = tables$session_index, session_status = tables$session_status,
                 detail_sources = plan$detail_manifest,
                 split_support = plan$split_support, split_labels = tables$split_labels,
                 split_inference = tables$split$inference, split_mouse_differences = tables$split$mouse_differences,
                 split_cohort_estimates = tables$split$cohort_estimates,
                 reference_inference = tables$reference$inference, reference_labels = tables$reference$labels,
                 reference_cohort_estimates = tables$reference$cohort_estimates)
  for (name in names(review)) {
    utils::write.csv(review[[name]], file.path(directory, paste0(name, ".csv")), row.names = FALSE, na = "")
  }
  save_tts_cv_rds(tables, file.path(directory, "tables.rds"))
  save_tts_cv_rds(metadata, file.path(directory, "metadata.rds"))
  write_heldout_summary(directory, plan, tables)
  labels <- tables$split_labels
  attention <- labels[labels$fit_status != "ok" | nzchar(labels$warnings), ]
  if (nrow(attention)) append_tts_cv_log(directory, with(attention, paste(session, design, fold, fit_status, reason, warnings)))
  for (job in plan$jobs) {
    extra <- job$block_evidence[!job$block_evidence$in_frozen_audit, ]
    if (nrow(extra)) append_tts_cv_log(directory, paste("Verified extra noncontributing terminal", extra$session, extra$block_ix))
  }
  verify_heldout_inputs(plan)
  index <- tables$session_index
  if (!identical(unname(heldout_path_hashes(index$result_path)), index$result_sha256)) {
    stop("Session result hashes changed before review publication.", call. = FALSE)
  }
  append_tts_cv_log(directory, sprintf("Completed held-out review after %.2f seconds", proc.time()[["elapsed"]] - started))
  files <- heldout_review_paths(key$source_sha256)
  save_tts_cv_rds(list(cache_key = key, output_sha256 = tts_cv_sha256(directory, files)),
                 file.path(directory, "complete.rds"))
  invisible(NULL)
}

# Inputs: review directory, plan and canonical tables. Writes a scientific
# summary with classification, choice-4 support, paired results and scripts.
write_heldout_summary <- function(directory, plan, tables) {
  labels <- tables$split_labels
  original <- tables$reference$labels
  old_label <- original$label[match(labels$session, original$session)]
  membership <- lapply(unique(labels$design), function(design) {
    rows <- labels$design == design
    comparable <- rows & labels$label != "unavailable" & old_label != "unavailable"
    sprintf("- %s. %d met, %d unmet and %d unavailable. %d of %d comparable labels agreed with the whole-session label.",
            gsub("_", " ", design), sum(rows & labels$label == "criterion-met"),
            sum(rows & labels$label == "criterion-unmet"), sum(rows & labels$label == "unavailable"),
            sum(comparable & labels$label == old_label), sum(comparable))
  })
  counts <- tables$choice_counts
  choice4 <- counts[counts$design == "five_fold" & counts$portion == "heldout" &
                      counts$stratum == "combined" & counts$position == 4L, ]
  support <- lapply(choice_outcomes, function(outcome) {
    blocks <- choice4$blocks[choice4$outcome == outcome]
    name <- if (outcome == "switch_persistence") "Previous-side choice probability" else "Correct choice probability"
    sprintf("- %s had no contributing blocks at choice 4 in %d of %d verified held-out session folds. %d had unknown counts.",
            name, sum(blocks == 0L, na.rm = TRUE), sum(!is.na(blocks)), sum(is.na(blocks)))
  })
  lines <- c("# Held-out context-switch comparison", "",
    "Use the additive lambda.min criterion fitted on shared blocks to compare choice probabilities on held-out blocks.",
    sprintf("Reviewed %d sessions from %d mice with rule %s version %s.",
            nrow(plan$roster), length(unique(plan$roster$mouse)), plan$rule$rule_id, plan$rule$rule_version),
    "The five-fold design is primary. The ten-fold and chronological designs check sensitivity.",
    "Shared and held-out differences can reflect event overlap, changing support and time within session.",
    if (identical(plan$scope$type, "session")) {
      sprintf("The saved whole-session label was %s. The session used seed %d.", original$label, plan$roster$seed)
    },
    "", "## Split labels and choice support", "", unlist(membership), unlist(support),
    "", "## Paired choice differences", "",
    if (identical(plan$scope$type, "session")) {
      "A single session provides a split and count diagnostic. Paired mouse inference is unavailable."
    } else {
      describe_choice_inference(subset(tables$split$inference, design == "five_fold" & portion == "heldout"))
    },
    "", "## Sessions", "", paste0("- ", plan$roster$session),
    "", "## Scripts", "",
    "- scripts/src/Rcode/run_context_switch_heldout.R",
    "- scripts/src/Rcode/run_context_switch_heldout_batch.R")
  writeLines(lines, file.path(directory, "SUMMARY.md"))
}
