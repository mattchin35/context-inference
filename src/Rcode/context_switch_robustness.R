# Review saved held-out and recorded-order comparisons without re-estimating labels.

.robustness_file <- NULL
.robustness_frame <- NULL
for (.robustness_frame in rev(sys.frames())) {
  if (!is.null(.robustness_frame$ofile)) {
    .robustness_file <- .robustness_frame$ofile
    break
  }
}
if (is.null(.robustness_file)) {
  .robustness_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  if (!file.exists(.robustness_file)) .robustness_file <- gsub("~+~", " ", .robustness_file, fixed = TRUE)
}
.robustness_dir <- dirname(normalizePath(.robustness_file, mustWork = TRUE))
.robustness_root <- dirname(dirname(.robustness_dir))
source(file.path(.robustness_dir, "run_context_switch_choice_comparison.R"), local = TRUE)
source(file.path(.robustness_dir, "context_switch_heldout_summaries.R"), local = TRUE)
source(file.path(.robustness_dir, "context_switch_heldout_io.R"), local = TRUE)
source(file.path(.robustness_dir, "context_switch_robustness_checks.R"), local = TRUE)
rm(.robustness_file, .robustness_frame)

# Inputs: two completed cohort report directories. Returns the absolute path
# to a new dated sibling report with descriptive tables and archived sources.
run_context_switch_robustness <- function(run_dir, order_run) {
  started <- proc.time()[["elapsed"]]
  run_dir <- absolute_tts_cv_path(run_dir, must_exist = TRUE)
  order_run <- absolute_tts_cv_path(order_run, must_exist = TRUE)
  saved <- read_robustness_inputs(run_dir, order_run)
  data <- saved$heldout
  contrasts <- robustness_contrasts(data$reference$mouse_differences, data$split$mouse_differences)
  influence <- summarize_robustness_influence(robustness_influence_inputs(contrasts, saved$order$mouse_differences))
  membership <- compare_robustness_membership(data$reference$mouse_differences, data$split$mouse_differences,
                                             data$split$fold_differences)
  whole <- robustness_whole_support(data$reference)
  support <- rbind(whole[names(data$split$mouse_fold_means)], data$split$mouse_fold_means)
  support <- summarize_robustness_support(support)
  audit <- audit_robustness_blocks(saved$block_evidence, data$reference$labels)
  stability <- summarize_robustness_label_stability(data$split_labels, data$reference$labels)
  omitted <- c("CT016_2026-04-17_142927", "CT016_2026-04-20_144511",
               "CT017_2026-04-16_151502", "CT017_2026-04-17_131606")
  omissions <- summarize_robustness_omissions(data, omitted)
  tables <- list(influence = influence, membership = membership, support = support,
                 block_audit = audit, label_stability = stability, omissions = omissions)
  publish_robustness_report(run_dir, order_run, saved, tables, omitted, started)
}

# Inputs: completed held-out and order report paths. Returns verified RDS
# tables, scoped block evidence and hashes of only the consumed artifacts.
read_robustness_inputs <- function(run_dir, order_run) {
  rule <- tts_primary_session_rule()
  heldout_source <- read_heldout_reference_marker(run_dir, c("metadata.rds", "tables.rds"), "Held-out report")
  order_files <- c("metadata.rds", "session_order_summary.rds")
  order_marker_sha <- tts_cv_sha256(order_run, "complete.rds")
  order_marker <- read_choice_completion(order_run, order_files)
  if (is.null(order_marker)) stop("Recorded-order report integrity or output hashes failed.", call. = FALSE)
  order_meta <- readRDS(file.path(order_run, "metadata.rds"))
  if (!identical(order_meta, order_marker$metadata)) {
    stop("Recorded-order metadata and completion marker disagree.", call. = FALSE)
  }
  order_sha <- c(order_marker$output_sha256[order_files], order_marker_sha)
  names(order_sha) <- file.path(order_run, names(order_sha))
  heldout_meta <- heldout_source$metadata
  for (metadata in list(heldout_meta, order_meta)) {
    if (!identical(metadata$rule_id, rule$id) || !identical(metadata$rule_version, rule$version) ||
        !identical(metadata$scope$type, "cohort")) {
      stop("Robustness requires completed cohort outputs for the primary rule version.", call. = FALSE)
    }
  }
  heldout <- readRDS(file.path(run_dir, "tables.rds"))
  order <- readRDS(file.path(order_run, "session_order_summary.rds"))
  index <- heldout$session_index
  keys <- c("mouse", "session")
  validate_tts_cv_roster(index)
  if (!nrow(index) || !identical(index, heldout_meta$cache_key$session_index)) {
    stop("Held-out session index differs from recorded cohort provenance.", call. = FALSE)
  }
  validate_heldout_reference_scope(heldout_meta$scope, index, "Held-out report")
  validate_heldout_reference_scope(order_meta$scope, index, "Recorded-order report")
  check_robustness_membership(index, heldout$reference$labels, order, rule)
  validate_tts_cv_columns(index, c("result_path", "result_sha256"), "verified session index")
  if (anyNA(index$result_path) || anyDuplicated(index$result_path) || !all(startsWith(index$result_path, "/"))) {
    stop("The saved session index requires unique absolute result paths.", call. = FALSE)
  }
  session_sha <- heldout_path_hashes(index$result_path)
  if (!identical(unname(session_sha), index$result_sha256)) stop("Session result hash integrity check failed.", call. = FALSE)
  blocks <- lapply(seq_len(nrow(index)), function(position) {
    result <- readRDS(index$result_path[position])
    identity <- index[position, keys]
    for (field in c("block_evidence", "split_labels", "choice_counts")) {
      validate_tts_cv_columns(result[[field]], keys, paste("saved session", field))
      if (!nrow(result[[field]]) || !all(result[[field]]$mouse %in% identity$mouse &
                                         result[[field]]$session %in% identity$session)) {
        stop("Session result rows disagree with the indexed mouse/session key.", call. = FALSE)
      }
    }
    result$block_evidence
  })
  sha <- c(heldout_source$sha256, order_sha, session_sha)
  if (!identical(heldout_path_hashes(names(sha)), sha)) {
    stop("A saved input hash changed while reading robustness evidence.", call. = FALSE)
  }
  list(heldout = heldout, order = order, block_evidence = do.call(rbind, blocks), input_sha256 = sha,
       scope = heldout_meta$scope, rule = rule,
       classification_sources = list(heldout = heldout_meta$classification_run, order = order_meta$source_run))
}

# Inputs: held-out session index, primary reference labels, saved order
# tables, and the primary rule. Returns NULL or rejects mismatched membership.
check_robustness_membership <- function(index, labels, order, rule) {
  keys <- c("mouse", "session")
  validate_tts_cv_columns(labels, c(keys, "label", "rule_id", "rule_version"), "reference labels")
  validate_tts_cv_columns(order$session_points, c(keys, "label"), "recorded-order membership")
  fields <- c("mouse", "paired", "difference")
  validate_tts_cv_columns(order$mouse_differences, fields, "recorded-order shifts")
  order_ids <- order$session_points
  planned <- heldout_summary_keys(index, keys)
  left <- heldout_summary_keys(labels, keys)
  right <- heldout_summary_keys(order_ids, keys)
  if (anyDuplicated(left) || anyDuplicated(right) || !setequal(left, planned) || !setequal(right, planned) ||
      !all(labels$rule_id %in% rule$id & labels$rule_version %in% rule$version &
             labels$label %in% c(choice_labels, "unavailable")) ||
      !identical(labels$label[match(planned, left)], order_ids$label[match(planned, right)])) {
    stop("Held-out and order primary session membership labels disagree.", call. = FALSE)
  }
  shifts <- order$mouse_differences
  expected_pairs <- vapply(split(labels$label, labels$mouse), function(groups) all(choice_labels %in% groups), logical(1))
  if (!is.numeric(shifts$difference) || !is.logical(shifts$paired) || anyNA(shifts$paired) ||
      anyDuplicated(shifts$mouse) || !setequal(shifts$mouse, names(expected_pairs)) ||
      !identical(shifts$paired, unname(expected_pairs[shifts$mouse])) ||
      any(shifts$paired != is.finite(shifts$difference))) {
    stop("Saved recorded-order shifts disagree with paired mouse membership.", call. = FALSE)
  }
  invisible(NULL)
}

# Inputs: normalized primary choice contrasts (pp) and recorded-order shifts
# (positions). Returns original effects and typed placeholders for empty cells.
robustness_influence_inputs <- function(contrasts, shifts) {
  scope <- c("whole_session", "five_fold_heldout")
  choice <- contrasts[contrasts$comparison %in% scope, c("comparison", "outcome", "contrast", "mouse", "difference_pp")]
  names(choice)[names(choice) == "difference_pp"] <- "difference"
  template <- expand.grid(comparison = scope, outcome = choice_outcomes,
                          contrast = c(paste0("choice_", 1:4), "average"), stringsAsFactors = FALSE)
  keys <- c("comparison", "outcome", "contrast")
  missing <- template[!heldout_summary_keys(template, keys) %in% heldout_summary_keys(choice, keys), ]
  missing$mouse <- rep(NA_character_, nrow(missing))
  missing$difference <- rep(NA_real_, nrow(missing))
  choice <- rbind(choice, missing)
  choice$units <- "percentage points"
  rbind(choice, data.frame(comparison = "recorded_order", outcome = "session_order", contrast = "shift",
                           mouse = shifts$mouse, difference = shifts$difference, units = "recorded-session positions"))
}

# Input: the archived whole-session summaries. Returns mouse/group rows and
# contributing IDs in the shared support schema, with no fold assignment.
robustness_whole_support <- function(reference) {
  whole <- reference$mouse_estimates[reference$mouse_estimates$stratum == "combined", ]
  session <- reference$session_estimates
  used <- session[session$stratum == "combined" & session$label %in% choice_labels & is.finite(session$value), ]
  keys <- c("mouse", "label", "outcome", "stratum", "position", "measure")
  whole$session_ids <- rep("", nrow(whole))
  if (nrow(used)) {
    ids <- stats::aggregate(used["session"], used[keys], combine_choice_session_ids)
    whole$session_ids <- ids$session[match(heldout_summary_keys(whole, keys), heldout_summary_keys(ids, keys))]
    whole$session_ids[is.na(whole$session_ids)] <- ""
  }
  whole$design <- "whole_session"
  whole$portion <- "whole"
  whole$fold <- NA_integer_
  whole$single_session <- whole$n_sessions == 1L
  whole$single_block <- ifelse(whole$measure == "retention", whole$starting_blocks == 1L, whole$blocks == 1L)
  whole
}

# Inputs: the two source paths, verified provenance, calculated tables,
# omitted IDs and elapsed clock start. Publishes a dated sibling report with
# exact numeric RDS, review CSVs, script snapshots and a final hash marker.
publish_robustness_report <- function(run_dir, order_run, saved, tables, omitted, started) {
  sources <- file.path("src", "Rcode", c("context_switch_robustness.R", "context_switch_robustness_checks.R",
    "context_switch_heldout_summaries.R", "context_switch_heldout_blocks.R", "context_switch_heldout_io.R",
    "context_switch_choice_summaries.R", "context_switch_paired_inference.R", "context_switch_choice_counts.R",
    "run_context_switch_choice_comparison.R", "tts_session_classification.R", tts_cv_source_names()))
  source_sha <- tts_cv_sha256(.robustness_root, sources)
  directory <- create_robustness_report(dirname(run_dir))
  append_tts_cv_log(directory, paste("Started descriptive robustness for", nrow(saved$scope$sessions), "sessions"),
                    paste("Held-out input", run_dir), paste("Order input", order_run),
                    paste("Omitted session IDs", paste(omitted, collapse = ", ")))
  tryCatch({
    review <- list(influence_omissions = tables$influence$omissions, influence_summary = tables$influence$summary,
                   membership = tables$membership, support = tables$support, block_reasons = tables$block_audit$block_reasons,
                   block_audit = tables$block_audit$summary, label_stability = tables$label_stability$sessions,
                   label_changes = tables$label_stability$changed_conditions,
                   label_stability_by_mouse = tables$label_stability$by_mouse,
                   chronological_labels = tables$label_stability$chronological, omissions = tables$omissions)
    for (name in names(review)) utils::write.csv(review[[name]], file.path(directory, paste0(name, ".csv")),
                                                row.names = FALSE, na = "")
    paths <- file.path("scripts", names(source_sha))
    for (index in seq_along(paths)) {
      path <- file.path(directory, paths[index])
      dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
      if (!file.copy(file.path(.robustness_root, names(source_sha)[index]), path)) stop("Could not archive ", paths[index])
    }
    if (!identical(unname(tts_cv_sha256(directory, paths)), unname(source_sha))) stop("Archived source hash changed.")
    metadata <- list(generator = "run_context_switch_robustness", version = "context_switch_robustness_v1",
                     r_version = R.version.string, heldout_run = run_dir, order_run = order_run, scope = saved$scope,
                     rule_id = saved$rule$id, rule_version = saved$rule$version, omitted_sessions = omitted,
                     input_sha256 = saved$input_sha256, source_sha256 = source_sha,
                     classification_sources = saved$classification_sources,
                     units = c(choice = "percentage points", order = "recorded-session positions", support = "counts"),
                     elapsed_seconds = proc.time()[["elapsed"]] - started)
    save_tts_cv_rds(tables, file.path(directory, "tables.rds"))
    save_tts_cv_rds(metadata, file.path(directory, "metadata.rds"))
    writeLines(robustness_summary_text(tables, metadata), file.path(directory, "SUMMARY.md"))
    if (!identical(heldout_path_hashes(names(saved$input_sha256)), saved$input_sha256)) {
      stop("Saved input hashes changed before publication.")
    }
    append_tts_cv_log(directory, sprintf("Completed robustness in %.2f seconds", proc.time()[["elapsed"]] - started))
    files <- c("tables.rds", "metadata.rds", "SUMMARY.md", "run.log", paste0(names(review), ".csv"), paths)
    save_tts_cv_rds(list(metadata = metadata, output_sha256 = tts_cv_sha256(directory, files)),
                   file.path(directory, "complete.rds"))
  }, error = function(failure) {
    append_tts_cv_log(directory, paste("Robustness failed", conditionMessage(failure)))
    stop(failure)
  })
  directory
}

# Input: writable absolute parent path. Returns newly allocated dated sibling.
create_robustness_report <- function(parent) {
  time <- format(Sys.time(), "%Y-%m-%d_%H%M%S", tz = "America/New_York")
  stem <- file.path(parent, paste0("context_switch_robustness_", time))
  for (suffix in 0:999) {
    path <- paste0(stem, if (suffix) sprintf("_%03d", suffix))
    if (dir.create(path, showWarnings = FALSE)) return(normalizePath(path, mustWork = TRUE))
    if (!dir.exists(path)) break
  }
  stop("Could not create a robustness report in ", parent, call. = FALSE)
}

# Inputs: canonical robustness tables and metadata. Returns Markdown lines
# describing paired support, leave-one-mouse-out ranges and descriptive changes.
robustness_summary_text <- function(tables, metadata) {
  influence <- tables$influence$summary
  main <- influence[influence$contrast %in% c("average", "shift") & is.finite(influence$minimum_omitted_mean), ]
  ranges <- with(main, sprintf("- %s %s. The mean was %+.3f %s. Omission means ranged from %+.3f to %+.3f.",
                               comparison, outcome, full_mean, units, minimum_omitted_mean, maximum_omitted_mean))
  losses <- tables$membership
  matched <- sum(losses$match_status == "matched")
  invalid <- subset(tables$block_audit$block_reasons, outcome == "tts" & reason == "invalid_tts")
  omitted <- subset(tables$omissions, contrast == "average")
  sensitivity <- with(omitted, sprintf("- %s %s. %+.3f to %+.3f percentage points, with %d to %d paired mice.",
                                       comparison, outcome, original_mean_pp, omitted_mean_pp,
                                       n_paired_original, n_paired_omitted))
  repeated <- tables$label_stability$sessions
  designs <- c(five_fold = "Five-fold", ten_fold = "Ten-fold")
  stability <- vapply(names(designs), function(design) {
    rows <- repeated[repeated$design == design, ]
    comparable <- !is.na(rows$n_agree)
    sprintf("- %s. %d of %d sessions had both labels across valid fits. %d of %d comparable fits agreed with the whole-session label.",
            designs[[design]], sum(rows$has_both_labels), sum(rows$n_valid > 0L),
            sum(rows$n_agree[comparable]), sum(rows$n_valid[comparable]))
  }, character(1))
  chronological <- tables$label_stability$chronological
  comparable <- chronological$label %in% choice_labels & chronological$whole_label %in% choice_labels
  chronological_summary <- sprintf("- Chronological split. %d of %d comparable labels agreed with the whole-session label.",
    sum(chronological$label[comparable] == chronological$whole_label[comparable]), sum(comparable))
  c("# Descriptive robustness of the context-switch comparisons", "",
    sprintf("Reviewed saved fitted-primary version %s comparisons for %d sessions.", metadata$rule_version,
            nrow(metadata$scope$sessions)),
    "", "## Mouse influence", "", ranges,
    "The omission ranges describe influence and carry no confidence level.",
    "", "## Membership and support", "",
    sprintf("%d comparisons used matched support. %d had identical support and %d were unavailable.",
            matched, sum(losses$match_status == "identical"), sum(losses$match_status == "unavailable")),
    "Matched estimates within a design use the intersection of supported folds before comparing common mice.",
    "", "## Incomplete blocks", "",
    sprintf("There were %d invalid nonopening TTS blocks. %d were final and %d were nonfinal.",
            nrow(invalid), sum(invalid$is_last_block), sum(!invalid$is_last_block)),
    "The four-session omission also removes early exposure. The comparison is descriptive.",
    "", paste0("- ", metadata$omitted_sessions), "", sensitivity,
    "", "## Label stability", "", stability, chronological_summary,
    "Agreement and fractions met use available fits. Overlapping fitting sets measure sensitivity to the split.",
    "", "## Script", "", "- scripts/src/Rcode/context_switch_robustness.R")
}

# Input: four CLI tokens for --run-dir and --order-run. Prints the output path.
main_context_switch_robustness <- function(arguments = commandArgs(TRUE)) {
  options <- c("--run-dir", "--order-run")
  if (length(arguments) != 4L || !setequal(arguments[c(1L, 3L)], options) ||
      any(startsWith(arguments[c(2L, 4L)], "--"))) {
    stop("Specify --run-dir and --order-run.", call. = FALSE)
  }
  paths <- stats::setNames(arguments[c(2L, 4L)], arguments[c(1L, 3L)])
  cat(run_context_switch_robustness(paths[["--run-dir"]], paths[["--order-run"]]), "\n", sep = "")
}

if (sys.nframe() == 0L) main_context_switch_robustness()
