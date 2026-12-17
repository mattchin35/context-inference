# Resolve recorded histories and prepare immutable context-switch TTS inputs.

for (.cohort_frame in rev(sys.frames())) {
  if (!is.null(.cohort_frame$ofile)) {
    .cohort_source <- dirname(normalizePath(.cohort_frame$ofile, mustWork = TRUE))
    break
  }
}
source(file.path(.cohort_source, "run_tts_batch.R"), local = TRUE)
source(file.path(.cohort_source, "run_tts_criterion.R"), local = TRUE)
source(file.path(.cohort_source, "tts_session_classification.R"), local = TRUE)
source(file.path(.cohort_source, "run_context_switch_engagement.R"), local = TRUE)
source(file.path(.cohort_source, "context_switch_heldout_blocks.R"), local = TRUE)
source(file.path(.cohort_source, "context_switch_heldout_io.R"), local = TRUE)
rm(.cohort_source, .cohort_frame)

# Input: character command-line tokens. Returns a named request with Date
# bounds, character selectors, versioned rule strings, and scalar flags.
parse_context_switch_rerun_args <- function(arguments = commandArgs(trailingOnly = TRUE)) {
  value_options <- c("cohort", "data-root", "mice", "from", "to", "sessions", "pilot", "snapshot",
                     "reference", "compare", "full", "example", "rules-file", "render-only")
  flag_options <- c("refresh", "preview")
  request <- list()
  seen <- character()
  index <- 1L
  while (index <= length(arguments)) {
    token <- arguments[[index]]
    option <- sub("^--", "", token)
    if (!startsWith(token, "--") || !option %in% c(value_options, flag_options)) {
      stop("Unknown rerun option: ", token, call. = FALSE)
    }
    if (option %in% seen) stop("Repeated rerun option: ", token, call. = FALSE)
    seen <- c(seen, option)
    key <- gsub("-", "_", option, fixed = TRUE)
    if (option %in% flag_options) {
      request[[key]] <- TRUE
    } else {
      index <- index + 1L
      if (index > length(arguments) || startsWith(arguments[[index]], "--") ||
          !nzchar(trimws(arguments[[index]]))) stop("Missing value for ", token, call. = FALSE)
      request[[key]] <- arguments[[index]]
    }
    index <- index + 1L
  }
  if (!is.null(request$render_only)) {
    if (length(seen) != 1L) stop("--render-only is a standalone operation.", call. = FALSE)
    return(request)
  }
  if (is.null(request$cohort) || !grepl("^[A-Za-z0-9][A-Za-z0-9_.-]*$", request$cohort)) {
    stop("Supply --cohort with a valid cohort name.", call. = FALSE)
  }
  request$preview <- isTRUE(request$preview)
  request$refresh <- isTRUE(request$refresh)
  if (request$refresh && !is.null(request$snapshot)) stop("Choose --refresh or --snapshot.", call. = FALSE)
  for (option in intersect(names(request), c("mice", "sessions", "compare", "full", "example"))) {
    request[[option]] <- split_context_switch_option(request[[option]], option)
  }
  for (option in intersect(names(request), c("from", "to"))) {
    value <- request[[option]]
    parsed <- as.Date(value, format = "%Y-%m-%d")
    if (is.na(parsed) || format(parsed, "%Y-%m-%d") != value) {
      stop("Invalid --", option, " date. Use YYYY-MM-DD.", call. = FALSE)
    }
    request[[option]] <- parsed
  }
  if (!is.null(request$from) && !is.null(request$to) && request$from > request$to) {
    stop("The --from date follows the --to date.", call. = FALSE)
  }
  if (!all(grepl("^[A-Za-z0-9][A-Za-z0-9_-]*$", request$mice))) stop("Invalid --mice IDs.", call. = FALSE)
  session_ids <- c(request$sessions, request$pilot)
  if (!all(grepl(context_switch_session_pattern(), session_ids))) {
    stop("--sessions and --pilot require full session IDs.", call. = FALSE)
  }
  if (is.null(request$reference)) request$reference <- "fitted_primary@1"
  if (!all(grepl("^[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+$", c(request$reference, request$compare, request$full)))) {
    stop("Rules require the ID@VERSION form.", call. = FALSE)
  }
  if (any(!request$full %in% request$compare)) stop("Each --full rule must be in --compare.", call. = FALSE)
  if (request$reference %in% request$compare) stop("--compare must contain alternatives to --reference.", call. = FALSE)
  if (!is.null(request$example) && (length(request$example) != 3L ||
      !all(grepl(context_switch_session_pattern(), head(request$example, 2L))) ||
      !grepl("^[0-9]+$", request$example[[3L]]))) {
    stop("--example requires MET_SESSION,UNMET_SESSION,BLOCK_ID.", call. = FALSE)
  }
  request
}

# Inputs: one comma-delimited character value and its option name. Returns
# unique trimmed character values. Empty entries, including trailing ones, fail.
split_context_switch_option <- function(value, option) {
  pieces <- trimws(strsplit(value, ",", fixed = TRUE)[[1L]])
  if (endsWith(value, ",") || any(!nzchar(pieces)) || anyDuplicated(pieces)) {
    stop("Supply distinct nonempty --", option, " values.", call. = FALSE)
  }
  pieces
}

# No inputs. Returns a character regex for one mouse and recorded timestamp.
context_switch_session_pattern <- function() "^[A-Za-z0-9_-]+_[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{6}$"

# No inputs. Returns the named exploratory paths, mice and published example.
context_switch_historical_preset <- function() {
  root <- "/home/matt/Documents/EXPERIMENTS/contextProjectData"
  cross <- file.path(root, "cross_mouse_analysis")
  list(data_root = root,
       directory = file.path(cross, "sac_tts", "sac_tts_2026-11-08_195003_cohort"),
       classification = file.path(cross, "tts_session_classification", "tts_session_classification_2026-12-14_201957"),
       choice = file.path(cross, "context_switch_choice_comparison", "context_switch_choice_comparison_2026-12-15_114539"),
       heldout = file.path(cross, "context_switch_heldout", "context_switch_heldout_2026-12-16_081947"),
       latency_manifest = file.path(cross, "context_switch_engagement", "engagement_baseline_2026-12-16", "manifest.csv"),
       mice = c("CT016", "CT017", "CT019", "CT020", "CT021", "CT022", "CT023", "CT024", "CT025"),
       example = c("CT024_2026-06-09_143852", "CT024_2026-06-01_155121", "3"))
}

# Input: parsed request. Returns the full keyed history, selected owner roster,
# scoped owner roster, long path/SHA-256 manifest, per-analysis status and
# unresolved folders. Keeps the resolved snapshot state for preparation.
resolve_context_switch_cohort <- function(request) {
  historical <- context_switch_historical_preset()
  exploratory <- identical(request$cohort, "exploratory")
  if (exploratory && !is.null(request$data_root) &&
      !identical(absolute_tts_cv_path(request$data_root, must_exist = TRUE), historical$data_root)) {
    stop("Use a new cohort name with a different data root.", call. = FALSE)
  }
  root <- if (exploratory) historical$data_root else request$data_root
  if (is.null(root)) stop("Supply --data-root to locate this cohort.", call. = FALSE)
  request$data_root <- absolute_tts_cv_path(root, must_exist = TRUE)
  if (!dir.exists(request$data_root)) stop("Data root is not a directory: ", request$data_root, call. = FALSE)
  cohort_root <- file.path(request$data_root, "cross_mouse_analysis", "tts_criterion", "summary_figures", request$cohort)
  previous_dir <- current_context_switch_snapshot(cohort_root)
  if (is.null(previous_dir) && exploratory) previous_dir <- historical$directory
  directory <- if (!is.null(request$snapshot)) absolute_tts_cv_path(request$snapshot, must_exist = TRUE) else previous_dir
  previous <- NULL
  if (!is.null(directory)) {
    previous <- read_context_switch_snapshot(directory, historical, request)
    for (name in c("mice", "from", "to", "sessions")) {
      requested <- request[[name]]
      saved <- previous$selection[[name]]
      same <- if (name %in% c("mice", "sessions")) setequal(requested, saved) else identical(requested, saved)
      if (!request$refresh && !is.null(requested) && !same) {
        stop("Selector --", name, " conflicts with the saved snapshot. Use --refresh or a new cohort name.", call. = FALSE)
      }
      if (is.null(requested)) request[[name]] <- saved
    }
  }
  historical_replay <- !request$refresh && identical(directory, historical$directory)
  if (historical_replay && is.null(request$example)) request$example <- historical$example

  if (is.null(previous) || request$refresh) {
    if (!length(request$mice)) stop("Supply --mice to select a new cohort.", call. = FALSE)
    discovered <- discover_context_switch_history(request$data_root, request$mice)
    history <- discovered$history
    roster <- select_context_switch_roster(history, request)
    unresolved <- discovered$unresolved
    roster <- context_switch_owner_paths(roster)
  } else {
    history <- previous$history
    roster <- previous$roster
    unresolved <- previous$unresolved
  }
  if (!is.null(request$pilot) && !request$pilot %in% roster$session) {
    stop("Pilot session is outside the selected roster: ", request$pilot, call. = FALSE)
  }
  scoped <- context_switch_scoped_roster(roster, request$pilot)
  replay <- !is.null(previous) && !request$refresh
  if (replay) {
    sources <- resolve_context_switch_trial_copies(scoped, previous$manifest, directory)
    scoped <- sources$roster
  }
  check_context_switch_trial_files(scoped)
  manifest <- if (replay) sources$manifest else context_switch_source_manifest(roster)
  status <- context_switch_input_status(scoped, manifest, historical_replay)
  if (is.null(previous) || request$refresh) directory <- NULL
  list(request = request, cohort_root = cohort_root, history = history, roster = roster,
       scope = list(type = if (is.null(request$pilot)) "cohort" else "session", sessions = scoped),
       manifest = manifest, status = status, unresolved = unresolved, snapshot_dir = directory,
       previous_dir = previous_dir, previous = previous, historical = historical_replay)
}

# Input: cohort root path. Returns the pinned directory path or NULL. A malformed
# pointer stops replay before any current-folder discovery is attempted.
current_context_switch_snapshot <- function(cohort_root) {
  marker <- file.path(cohort_root, "CURRENT_SNAPSHOT")
  if (!file.exists(marker)) return(NULL)
  value <- readLines(marker, warn = FALSE)
  if (length(value) != 1L || !startsWith(value, "/")) stop("Invalid current snapshot pointer: ", marker, call. = FALSE)
  absolute_tts_cv_path(value, must_exist = TRUE)
}

# Inputs: absolute data root and mouse IDs. Returns sorted full recorded history
# and unresolved task folders. Date and order describe actual recording starts.
discover_context_switch_history <- function(root, mice) {
  histories <- list()
  unresolved <- character()
  for (mouse in sort(mice, method = "radix")) {
    mouse_dir <- file.path(root, mouse)
    folders <- list.dirs(mouse_dir, recursive = FALSE, full.names = TRUE)
    folders <- folders[endsWith(folders, "_latent_inference")]
    for (folder in folders) {
      rows <- discover_context_switch_recording(folder, mouse)
      if (nrow(rows)) histories[[length(histories) + 1L]] <- rows else unresolved <- c(unresolved, folder)
    }
  }
  if (!length(histories)) {
    stop("No recordings with full session IDs. Unresolved task folders: ", paste(unresolved, collapse = ", "), call. = FALSE)
  }
  history <- do.call(rbind, histories)
  if (anyDuplicated(history$session)) {
    duplicate <- duplicated(history$session) | duplicated(history$session, fromLast = TRUE)
    stop("Duplicate recorded session IDs: ", paste(history$processed_dir[duplicate], collapse = ", "), call. = FALSE)
  }
  history <- history[order(history$mouse, history$session, method = "radix"), ]
  rownames(history) <- NULL
  list(history = rank_tts_classification_roster(history), unresolved = data.frame(path = unresolved))
}

# Inputs: one task folder and its expected mouse. Returns keyed recording rows
# using primary block CSVs, original/augmented trial names, and exact log paths.
discover_context_switch_recording <- function(folder, mouse) {
  processed <- absolute_tts_cv_path(file.path(folder, "processed"))
  files <- list.files(processed, full.names = TRUE)
  primary <- files[endsWith(files, "_block_performance.csv") &
                     !grepl("_(dynamax_exemplar_hmm|exemplar_likelihood_hmm)_block_performance[.]csv$", files)]
  recording_dirs <- list.dirs(file.path(folder, "rpi"), recursive = FALSE, full.names = TRUE)
  logs <- file.path(recording_dirs, paste0(basename(recording_dirs), ".log"))
  logs <- logs[file.exists(logs) & !dir.exists(logs)]
  log_ids <- sub("[.]log$", "", basename(logs))
  valid_logs <- grepl(context_switch_session_pattern(), log_ids)
  logs <- logs[valid_logs]
  log_ids <- log_ids[valid_logs]
  log_mice <- sub("_[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{6}$", "", log_ids)
  canonical <- match(paste0(mouse, substring(log_ids, nchar(log_mice) + 1L)), log_ids)
  aliases <- which(log_mice != mouse & !is.na(canonical))
  # Keep the canonical log when a differently named copy matches it byte for byte.
  duplicates <- aliases[context_switch_path_hashes(logs[aliases]) ==
                        context_switch_path_hashes(logs[canonical[aliases]])]
  kept <- !seq_along(log_ids) %in% duplicates
  logs <- logs[kept]
  log_ids <- log_ids[kept]
  trials <- files[endsWith(files, "_trials.csv")]
  trial_ids <- sub("(_augmented)?_trials[.]csv$", "", basename(trials))
  valid <- grepl(context_switch_session_pattern(), trial_ids)
  trials <- trials[valid]
  trial_ids <- trial_ids[valid]
  block_ids <- character(length(primary))
  for (index in seq_along(primary)) {
    path <- primary[[index]]
    identity <- read_tts_csv_identity(path)
    expected <- sub("_block_performance[.]csv$", "", basename(path))
    if (identity$mouse != mouse || (grepl(context_switch_session_pattern(), expected) && identity$session != expected)) {
      stop("Mouse/session identity disagrees with primary block CSV: ", path, call. = FALSE)
    }
    block_ids[[index]] <- if (grepl(context_switch_session_pattern(), identity$session)) identity$session else expected
  }
  valid <- grepl(context_switch_session_pattern(), block_ids)
  primary <- primary[valid]
  block_ids <- block_ids[valid]
  if (anyDuplicated(block_ids)) stop("Ambiguous multiple primary block CSVs for one owner in ", processed, call. = FALSE)
  for (index in seq_along(trials)) {
    row <- utils::read.csv(trials[[index]], nrows = 1L, stringsAsFactors = FALSE)
    if (!nrow(row)) next
    trial_keys <- intersect(c("session", "source_session_id", "session_id", "session_ID"), names(row))
    mouse_keys <- intersect(c("mouse", "source_mouse"), names(row))
    if ((length(trial_keys) && resolve_tts_identity(row, trial_keys, "session") != trial_ids[[index]]) ||
        (length(mouse_keys) && resolve_tts_identity(row, mouse_keys, "mouse") != mouse)) {
      stop("Mouse/session identity disagrees with trial CSV: ", trials[[index]], call. = FALSE)
    }
  }
  ids <- unique(c(block_ids, trial_ids, log_ids))
  expected_mouse <- sub("_[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{6}$", "", ids)
  if (any(expected_mouse != mouse)) stop("Recorded mouse ownership disagrees in ", folder, call. = FALSE)
  data.frame(mouse = rep(mouse, length(ids)), session = ids, processed_dir = rep(processed, length(ids)),
             input_csv = primary[match(ids, block_ids)], recording = logs[match(ids, log_ids)])
}

# Inputs: ranked history data.frame and parsed request. Returns the selected
# rows after inclusive filters, with seeds based on sorted full roster positions.
select_context_switch_roster <- function(history, request) {
  selected <- rep(TRUE, nrow(history))
  if (!is.null(request$from)) selected <- selected & history$session_date >= request$from
  if (!is.null(request$to)) selected <- selected & history$session_date <= request$to
  if (!is.null(request$sessions)) {
    absent <- setdiff(request$sessions, history$session[selected])
    if (length(absent)) stop("Requested sessions are outside the selected history: ", paste(absent, collapse = ", "), call. = FALSE)
    selected <- selected & history$session %in% request$sessions
  }
  roster <- history[selected, , drop = FALSE]
  if (!nrow(roster)) stop("No recorded sessions match the cohort selection.", call. = FALSE)
  rownames(roster) <- NULL
  roster$seed <- 12345L + seq_len(nrow(roster)) - 1L
  roster
}

# Input: keyed selected roster with processed directory and optional block path.
# Returns the same rows with all expected original and derived source paths.
context_switch_owner_paths <- function(roster) {
  stem <- file.path(roster$processed_dir, roster$session)
  missing <- is.na(roster$input_csv)
  roster$input_csv[missing] <- paste0(stem[missing], "_block_performance.csv")
  roster$trial_csv <- paste0(stem, "_trials.csv")
  roster$augmented_csv <- paste0(stem, "_augmented_trials.csv")
  roster$persistence_summary <- paste0(stem, "_switch_persistence_summary.csv")
  roster$persistence_detail <- paste0(stem, "_switch_persistence_trials.csv")
  roster$accuracy_summary <- paste0(stem, "_post_first_correct_accuracy_summary.csv")
  roster$accuracy_detail <- paste0(stem, "_post_first_correct_accuracy_trials.csv")
  roster
}

# Inputs: selected roster data.frame and optional pilot full ID (character(1)).
# Returns the matching rows, keeping their original rank and seed.
context_switch_scoped_roster <- function(roster, pilot) {
  if (is.null(pilot)) return(roster)
  roster[roster$session == pilot, , drop = FALSE]
}

# Inputs: scoped owner roster, pinned long manifest and absolute replay path.
# Returns effective roster and manifest paths. A saved raw trial file qualifies
# only if it has the pinned SHA-256 and the original path is missing or changed.
resolve_context_switch_trial_copies <- function(roster, manifest, directory) {
  copies <- file.path(directory, "trials", paste0(roster$session, "_trials.csv"))
  candidates <- which(file.exists(copies) & !dir.exists(copies))
  if (length(candidates)) {
    trial_rows <- which(manifest$kind == "trial")
    indices <- trial_rows[match(roster$session[candidates], manifest$session[trial_rows])]
    pinned <- manifest$sha256[indices]
    copied <- context_switch_path_hashes(copies[candidates])
    verified <- which(!is.na(pinned) & !is.na(copied) & copied == pinned)
    candidates <- candidates[verified]
    indices <- indices[verified]
    pinned <- pinned[verified]
    live <- context_switch_path_hashes(roster$trial_csv[candidates])
    replace <- is.na(live) | live != pinned
    roster$trial_csv[candidates[replace]] <- copies[candidates[replace]]
    manifest$path[indices[replace]] <- copies[candidates[replace]]
  }
  list(roster = roster, manifest = manifest)
}

# Input: scoped roster with expected original trial paths. Returns NULL or one
# error naming all missing owners and paths before analysis is prepared.
check_context_switch_trial_files <- function(roster) {
  missing <- !file.exists(roster$trial_csv) | dir.exists(roster$trial_csv)
  if (any(missing)) {
    owners <- roster[missing, ]
    stop("Missing required original trial CSVs:\n",
         paste(owners$mouse, owners$session, owners$trial_csv, sep = "  ", collapse = "\n"), call. = FALSE)
  }
  invisible(NULL)
}

# Inputs: absolute file paths. Returns a character SHA-256 vector aligned to
# those paths, with NA for absent optional inputs.
context_switch_path_hashes <- function(paths) {
  present <- !is.na(paths) & file.exists(paths) & !dir.exists(paths)
  hashes <- rep(NA_character_, length(paths))
  if (any(present)) {
    unique_paths <- unique(paths[present])
    # Keep each shell command below argument limits for large cohorts.
    groups <- split(unique_paths, (seq_along(unique_paths) - 1L) %/% 24L)
    digests <- unlist(lapply(groups, hash_context_switch_path_group), use.names = FALSE)
    hashes[present] <- digests[match(paths[present], unique_paths)]
  }
  hashes
}

# Input: a small character vector of absolute paths. Returns SHA-256 values
# in supplied order, with no units.
hash_context_switch_path_group <- function(paths) unname(tts_cv_sha256("/", substring(paths, 2L)))

# Input: keyed wide owner path table. Returns n_sessions by eight input-kind
# rows with character mouse/session/kind/path and an optional file digest.
context_switch_source_manifest <- function(roster, historical = FALSE) {
  columns <- c(recording = "recording", block = "input_csv", trial = "trial_csv", augmented = "augmented_csv",
               persistence_summary = "persistence_summary", persistence_detail = "persistence_detail",
               accuracy_summary = "accuracy_summary", accuracy_detail = "accuracy_detail")
  manifest <- roster[rep(seq_len(nrow(roster)), each = length(columns)), c("mouse", "session"), drop = FALSE]
  manifest$kind <- rep(names(columns), nrow(roster))
  manifest$path <- as.vector(t(roster[unname(columns)]))
  manifest$sha256 <- NA_character_
  # Historical TTS provenance comes from the frozen tables, not live block CSVs.
  if (!historical) manifest$sha256 <- context_switch_path_hashes(manifest$path)
  rownames(manifest) <- NULL
  manifest
}

# Inputs: scoped owner roster, long manifest and a historical replay flag.
# Returns a session/analysis status table with source coverage and specific
# missing fields. Timing fields in the project trial schema use epoch seconds.
context_switch_input_status <- function(roster, manifest, historical) {
  rows <- vector("list", nrow(roster))
  for (index in seq_len(nrow(roster))) {
    owner <- roster[index, , drop = FALSE]
    source <- manifest[manifest$session == owner$session, ]
    present <- source$kind[!is.na(source$sha256)]
    raw <- utils::read.csv(owner$trial_csv, nrows = 1L, stringsAsFactors = FALSE)
    trial_owner <- intersect(c("session", "source_session_id", "session_id", "session_ID"), names(raw))
    mouse_owner <- intersect(c("mouse", "source_mouse"), names(raw))
    if (nrow(raw) && ((length(trial_owner) && resolve_tts_identity(raw, trial_owner, "session") != owner$session) ||
        (length(mouse_owner) && resolve_tts_identity(raw, mouse_owner, "mouse") != owner$mouse))) {
      stop("Mouse/session identity disagrees with original trial CSV: ", owner$trial_csv, call. = FALSE)
    }
    absent <- setdiff(c("session_ID", "cur_trial", "cur_block", "state", "action", "correct", "reward", "start_time", "choice_time"), names(raw))
    block <- historical || "block" %in% present
    can_generate <- block && "augmented" %in% present
    missing_derivatives <- setdiff(c("persistence_summary", "persistence_detail", "accuracy_summary", "accuracy_detail"), present)
    pending_reason <- if (length(missing_derivatives)) paste("Missing", paste(missing_derivatives, collapse = ", ")) else
      if (historical) "" else "Derived files require source verification."
    rows[[index]] <- data.frame(mouse = owner$mouse, session = owner$session,
      analysis = c("exposure", "criterion", "choice", "heldout", "latency"),
      status = c("available", if (block) "pending" else "unavailable",
                 if (historical) "available" else if (can_generate) "can_generate" else "unavailable",
                 if (block) "pending" else "unavailable",
                 if (!length(absent) && block && ("accuracy_detail" %in% present || can_generate)) "pending" else "unavailable"),
      reason = c("", if (block) "Requires eligible blocks and a successful fit." else "Missing primary block CSV.",
                 pending_reason, if (block) pending_reason else "No block audit.",
                 if (length(absent)) paste("Missing original trial columns", paste(absent, collapse = ", ")) else
                   if (!block) "No block audit." else if (!"accuracy_detail" %in% present) "Requires verified trial-to-block mapping." else ""))
  }
  do.call(rbind, rows)
}

# Inputs: absolute snapshot directory, historical preset and parsed request.
# Returns the saved selection/history/roster/input hashes. Historical exposure
# uses the checked published classification order rather than live discovery.
read_context_switch_snapshot <- function(directory, historical, request) {
  if (identical(directory, historical$directory)) return(read_historical_context_switch_snapshot(historical))
  saved <- read_context_switch_stage_member(directory, "snapshot.rds")
  if (!identical(saved$version, "context_switch_snapshot_v1") ||
      !identical(saved$cohort, request$cohort) || !identical(saved$data_root, request$data_root)) {
    stop("Snapshot belongs to a different cohort/data root or version: ", directory, call. = FALSE)
  }
  verify_context_switch_snapshot_files(directory, saved$frozen_sha256)
  saved
}

# Inputs: existing snapshot directory and named SHA-256 vector for its tables.
# Returns invisible NULL, or fails when any frozen file is missing or changed.
verify_context_switch_snapshot_files <- function(directory, expected) {
  actual <- tts_cv_sha256(directory, names(expected))
  if (!identical(actual, expected)) {
    stop("Snapshot SHA-256 changed: ", paste(names(expected)[actual != expected], collapse = ", "), call. = FALSE)
  }
  invisible(NULL)
}

# Inputs: completed stage directory and one relative RDS filename. Returns the
# saved R object after checking its bytes against the completion marker.
read_context_switch_stage_member <- function(directory, file) {
  expected <- readRDS(file.path(directory, "complete.rds"))$output_sha256[file]
  verify_context_switch_snapshot_files(directory, expected)
  readRDS(file.path(directory, file))
}

# Input: historical preset paths. Returns a read-only snapshot record with its
# frozen scientific inputs, published exposure ranks and independently pinned
# trial and choice source hashes. No current processed block values are read.
read_historical_context_switch_snapshot <- function(preset) {
  input_names <- c("blocks.csv", "audit.csv", "session_paths.csv", "cv_folds.csv", "parameters.csv")
  hashes <- tts_cv_sha256(preset$directory, input_names)
  verify_criterion_historical_pins(hashes)
  roster <- read_tts_cv_csv(file.path(preset$directory, "session_paths.csv"),
                            c(mouse = "character", session = "character", input_csv = "character"))
  ranked <- read_context_switch_stage_member(preset$classification, "sessions.rds")
  roster <- roster[order(roster$mouse, roster$session, method = "radix"), ]
  rows <- match(roster$session, ranked$session)
  if (!setequal(roster$session, ranked$session) || anyDuplicated(ranked$session) || any(roster$mouse != ranked$mouse[rows])) {
    stop("Historical exposure and selected roster owners differ.", call. = FALSE)
  }
  roster$session_order <- ranked$session_order[rows]
  roster$session_date <- ranked$session_date[rows]
  roster$processed_dir <- dirname(roster$input_csv)
  roster$recording <- NA_character_
  roster$seed <- 12345L + seq_len(nrow(roster)) - 1L
  rownames(roster) <- NULL
  roster <- context_switch_owner_paths(roster)
  check_context_switch_latency_manifest(preset)
  timing <- utils::read.csv(preset$latency_manifest, stringsAsFactors = FALSE)
  choices <- read_context_switch_stage_member(preset$choice, "metadata.rds")$count_source_manifest
  details <- read_context_switch_stage_member(preset$heldout, "metadata.rds")$detail_manifest
  manifest <- context_switch_source_manifest(roster, historical = TRUE)
  manifest <- pin_context_switch_manifest(manifest, timing, "trial", "raw_path", "raw_sha256")
  manifest <- pin_context_switch_manifest(manifest, timing, "accuracy_detail", "mapping_path", "mapping_sha256")
  for (outcome in c(persistence = "switch_persistence", accuracy = "post_first_correct_accuracy")) {
    prefix <- if (outcome == "switch_persistence") "persistence" else "accuracy"
    manifest <- pin_context_switch_manifest(manifest, choices[choices$outcome == outcome, ],
                                            paste0(prefix, "_summary"), "summary_path", "summary_sha256")
    if (prefix == "persistence") {
      manifest <- pin_context_switch_manifest(manifest, details[details$outcome == outcome, ],
                                              "persistence_detail", "detail_path", "detail_sha256")
    }
  }
  history <- roster[c("mouse", "session", "processed_dir", "input_csv", "recording", "session_date", "session_order")]
  list(selection = list(mice = preset$mice), roster = roster, history = history, manifest = manifest,
       unresolved = data.frame(path = character()), frozen_sha256 = hashes)
}

# Input: preset with the independently verified latency manifest path. Returns
# invisible NULL after checking the exact manifest before trusting its pins.
check_context_switch_latency_manifest <- function(preset) {
  file <- basename(preset$latency_manifest)
  expected <- stats::setNames("c4f8d5e6424632ffe60671f7e8b3c47b905ca5c72bfad85f46c6b0bb444c7fca", file)
  verify_context_switch_snapshot_files(dirname(preset$latency_manifest), expected)
}

# Inputs: long manifest, keyed pinned source table, input-kind name and column
# names for paths and hashes. Returns the manifest with those hashes attached.
pin_context_switch_manifest <- function(manifest, pins, kind, path_col, hash_col) {
  owner <- manifest$kind == kind
  indices <- match(manifest$session[owner], pins$session)
  if (anyNA(indices) || anyDuplicated(pins$session) ||
      !identical(manifest$mouse[owner], pins$mouse[indices]) ||
      !identical(manifest$path[owner], pins[[path_col]][indices]) ||
      !all(grepl("^[0-9a-f]{64}$", pins[[hash_col]][indices]))) {
    stop("Historical ", kind, " paths, owners, or SHA-256 pins differ from the roster.", call. = FALSE)
  }
  manifest$sha256[owner] <- pins[[hash_col]][indices]
  manifest
}

# Inputs: resolved cohort and snapshot/pilot flags attached to its request.
# Returns verified cohort tables, tuning folds, CV feasibility, status, changes,
# directory/roster digest (NULL for a fresh preview), and exact snapshot hashes.
prepare_context_switch_snapshot <- function(resolved) {
  check_context_switch_trial_files(resolved$scope$sessions)
  directory <- resolved$snapshot_dir
  verify_context_switch_live_sources(resolved)
  if (!is.null(directory)) {
    hashes <- resolved$previous$frozen_sha256
    verify_context_switch_snapshot_files(directory, hashes)
    cohort <- read_tts_cv_cohort(directory)
    folds <- read_tts_cv_csv(file.path(directory, "cv_folds.csv"),
                            c(mouse = "character", session = "character", row_id = "character", fold_id = "numeric"))
    changes <- resolved$previous$changes
  } else {
    cohort <- prepare_context_switch_blocks(resolved)
    folds <- context_switch_tuning_folds(cohort, resolved$roster)
    changes <- context_switch_snapshot_changes(resolved)
    hashes <- NULL
  }
  join_criterion_saved_folds(cohort, folds)
  cv <- assign_tts_cv_folds(cohort$blocks, cohort$sessions, 10L, 0L)
  status <- context_switch_prepared_status(resolved, cohort, cv$support)
  if (is.null(directory) && !resolved$request$preview) {
    saved <- write_context_switch_snapshot(resolved, cohort, folds, status, changes)
    directory <- saved$directory
    hashes <- saved$hashes
  }
  list(directory = directory, cohort = cohort, folds = folds, cv = cv, changes = changes, status = status,
       roster_sha256 = unname(hashes["session_paths.csv"]), frozen_sha256 = hashes)
}

# Input: resolved cohort with original path hashes. Returns invisible NULL or
# identifies every changed pinned source in the selected analysis scope.
verify_context_switch_live_sources <- function(resolved) {
  manifest <- resolved$manifest
  required <- if (resolved$historical) !is.na(manifest$sha256) else
    manifest$kind %in% c("trial", "block", "augmented") & (!is.na(manifest$sha256) | manifest$kind == "trial")
  scoped <- manifest$session %in% resolved$scope$sessions$session
  files <- manifest[required & scoped, , drop = FALSE]
  actual <- context_switch_path_hashes(files$path)
  changed <- is.na(actual) | is.na(files$sha256) | actual != files$sha256
  if (any(changed)) {
    files <- files[changed, ]
    stop("Source SHA-256 changed for selected sessions:\n",
         paste(files$mouse, files$session, files$path, sep = "  ", collapse = "\n"), call. = FALSE)
  }
  invisible(NULL)
}

# Input: resolved cohort and original primary block manifest. Returns blocks
# and audit via prepare_tts_blocks(), with denominator-safe owner rows even
# when no block audit exists. TTS is choices, previous rewards are counts.
prepare_context_switch_blocks <- function(resolved) {
  sessions <- resolved$roster[c("mouse", "session", "input_csv")]
  sources <- resolved$manifest[resolved$manifest$kind == "block" & !is.na(resolved$manifest$sha256), ]
  prepared <- vector("list", nrow(sources))
  for (index in seq_len(nrow(sources))) {
    entry <- sources[index, , drop = FALSE]
    raw <- utils::read.csv(entry$path, stringsAsFactors = FALSE)
    result <- prepare_tts_blocks(raw)
    if (!nrow(result$audit) || any(result$audit$mouse != entry$mouse | result$audit$session != entry$session)) {
      stop("Primary block CSV disagrees with recorded owner: ", entry$path, call. = FALSE)
    }
    prepared[[index]] <- result
  }
  if (!length(prepared)) {
    blocks <- data.frame(mouse = character(), session = character(), row_id = character(), block_ix = numeric(),
                         tts = numeric(), nrew = numeric(), side = factor(levels = c("right", "left")),
                         is_first_block = logical())
    audit <- blocks[c("mouse", "session", "row_id", "block_ix", "is_first_block")]
    audit$included <- logical()
    audit$exclusion_reason <- character()
  } else {
    blocks <- bind_tts_session_tables(lapply(prepared, `[[`, "blocks"))
    audit <- bind_tts_session_tables(lapply(prepared, `[[`, "audit"))
  }
  list(blocks = blocks, audit = audit, sessions = sessions)
}

# Inputs: prepared cohort tables and sorted full seeded roster. Returns fold
# keys in prepared row order, only for sessions with five or more eligible blocks.
context_switch_tuning_folds <- function(cohort, roster) {
  positions <- match(cohort$blocks$session, roster$session)
  split_rows <- split(seq_along(positions), factor(positions, levels = seq_len(nrow(roster))))
  folds <- rep(NA_integer_, nrow(cohort$blocks))
  for (index in which(lengths(split_rows) >= 5L)) {
    rows <- split_rows[[index]]
    folds[rows] <- make_block_cv_folds(length(rows), roster$seed[[index]])
  }
  assigned <- !is.na(folds)
  keys <- cohort$blocks[assigned, c("mouse", "session", "row_id"), drop = FALSE]
  keys$fold_id <- folds[assigned]
  keys
}

# Input: resolved fresh or refresh request with the preceding saved state.
# Returns a mouse/session/change/scope/reason table for recorded history and
# selected inputs. Changed exposure is distinct from changed fit inputs.
context_switch_snapshot_changes <- function(resolved) {
  previous <- resolved$previous
  changes <- data.frame(mouse = character(), session = character(), change = character(),
                        scope = character(), reason = character())
  for (scope in c("history", "roster")) {
    current <- resolved[[scope]]
    old <- previous[[scope]]
    added <- current[!current$session %in% old$session, c("mouse", "session"), drop = FALSE]
    if (nrow(added)) changes <- rbind(changes, transform(added, change = "added", scope = scope, reason = "New owner."))
    if (is.null(old)) next
    removed <- old[!old$session %in% current$session, c("mouse", "session"), drop = FALSE]
    if (nrow(removed)) changes <- rbind(changes, transform(removed, change = "removed", scope = scope, reason = "No longer selected."))
    common <- current[current$session %in% old$session, , drop = FALSE]
    old <- old[match(common$session, old$session), , drop = FALSE]
    changed <- common$session_order != old$session_order | common$processed_dir != old$processed_dir
    reason <- rep("Recorded position or directory changed.", nrow(common))
    if (scope == "roster") {
      new_files <- resolved$manifest[resolved$manifest$session %in% common$session, ]
      old_files <- previous$manifest[match(paste(new_files$session, new_files$kind),
                                           paste(previous$manifest$session, previous$manifest$kind)), ]
      files_changed <- !context_switch_same_values(new_files$path, old_files$path) |
        !context_switch_same_values(new_files$sha256, old_files$sha256)
      changed_inputs <- common$session %in% new_files$session[files_changed]
      reason[changed_inputs] <- "Source path or SHA-256 changed."
      changed <- changed | changed_inputs
    }
    if (any(changed)) changes <- rbind(changes, transform(common[changed, c("mouse", "session")],
      change = "changed", scope = scope, reason = reason[changed]))
  }
  changes
}

# Inputs: equal-length vectors. Returns logical elementwise equality treating
# two NA values as an equal pair.
context_switch_same_values <- function(a, b) (is.na(a) & is.na(b)) | (!is.na(a) & !is.na(b) & a == b)

# Inputs: resolved scoped status, prepared cohort and CV owner support. Returns
# preview status with criterion block minima and source alignment checks.
context_switch_prepared_status <- function(resolved, cohort, support) {
  status <- resolved$status
  status$n_eligible <- support$n_eligible[match(status$session, support$session)]
  too_short <- status$analysis == "criterion" & status$n_eligible < 5L & status$status == "pending"
  status$status[too_short] <- "unavailable"
  status$reason[too_short] <- "Fewer than five eligible blocks for criterion tuning."
  if (!resolved$request$preview || resolved$historical) return(status)
  for (index in seq_len(nrow(resolved$scope$sessions))) {
    owner <- resolved$scope$sessions[index, , drop = FALSE]
    audit <- cohort$audit[cohort$audit$session == owner$session, , drop = FALSE]
    if (!nrow(audit)) next
    blocks <- cohort$blocks[cohort$blocks$session == owner$session, , drop = FALSE]
    source <- resolved$manifest[resolved$manifest$session == owner$session, ]
    present <- source$kind[!is.na(source$sha256)]
    for (analysis in c("latency", "heldout")) {
      row <- status$session == owner$session & status$analysis == analysis
      if (status$status[row] != "pending") next
      needed <- if (analysis == "latency") "accuracy_detail" else c("accuracy_detail", "persistence_detail")
      if (!all(needed %in% present)) next
      result <- tryCatch(check_context_switch_detail_alignment(owner, audit, blocks, analysis), error = identity)
      if (inherits(result, "error")) {
        status$status[row] <- if (all(c("block", "augmented") %in% present)) "can_generate" else "unavailable"
        status$reason[row] <- conditionMessage(result)
      } else {
        status$reason[row] <- "Existing detail aligns with original block keys."
      }
    }
  }
  status
}

# Inputs: one wide roster row, its original audit and eligible TTS block rows,
# and latency/heldout analysis name. Returns invisible NULL or a source error.
# Latency reads the project's raw epoch-second columns; block IDs are unitless.
check_context_switch_detail_alignment <- function(owner, audit, blocks, analysis) {
  accuracy <- read_heldout_trials(owner$accuracy_detail, owner)
  if (analysis == "heldout") {
    persistence <- read_heldout_trials(owner$persistence_detail, owner)
    prepare_block_choices(audit, blocks, persistence, accuracy, allow_extra_terminal = FALSE)
  } else {
    if (!setequal(audit$block_ix, accuracy$block_ix)) stop("Accuracy detail block keys differ from the original audit.", call. = FALSE)
    trials <- read_engagement_trials(owner, audit, blocks)
    if (!any(is.finite(trials$start_time) & is.finite(trials$choice_time))) {
      stop("No finite trial start and choice times in seconds.", call. = FALSE)
    }
  }
  invisible(NULL)
}

# Inputs: resolved cohort plus verified TTS tables and status/change tables.
# Returns the immutable dated directory and named SHA-256 vector for its files.
# A partially written directory is never published as the current snapshot.
write_context_switch_snapshot <- function(resolved, cohort, folds, status, changes) {
  directory <- new_criterion_directory(file.path(resolved$cohort_root, "snapshots"))
  completed <- FALSE
  on.exit(if (!completed) unlink(directory, recursive = TRUE))
  tables <- list("blocks.csv" = cohort$blocks, "audit.csv" = cohort$audit, "session_paths.csv" = cohort$sessions,
                 "cv_folds.csv" = folds, "history.csv" = resolved$history, "input_manifest.csv" = resolved$manifest,
                 "changes.csv" = changes, "preview_status.csv" = status)
  for (name in names(tables)) utils::write.csv(tables[[name]], file.path(directory, name), row.names = FALSE)
  saved_cohort <- read_tts_cv_cohort(directory)
  saved_folds <- read_tts_cv_csv(file.path(directory, "cv_folds.csv"),
                                c(mouse = "character", session = "character", row_id = "character", fold_id = "numeric"))
  join_criterion_saved_folds(saved_cohort, saved_folds)
  verify_context_switch_live_sources(resolved)
  hashes <- tts_cv_sha256(directory, names(tables))
  saved <- list(version = "context_switch_snapshot_v1", cohort = resolved$request$cohort,
                data_root = resolved$request$data_root, selection = resolved$request[intersect(c("mice", "from", "to", "sessions"), names(resolved$request))],
                frozen_sha256 = hashes, history = resolved$history, roster = resolved$roster, manifest = resolved$manifest,
                unresolved = resolved$unresolved, changes = changes)
  save_tts_cv_rds(saved, file.path(directory, "snapshot.rds"))
  save_tts_cv_rds(list(output_sha256 = tts_cv_sha256(directory, "snapshot.rds")), file.path(directory, "complete.rds"))
  completed <- TRUE
  list(directory = directory, hashes = hashes)
}

# Inputs: resolved cohort and its prepared snapshot, after report verification.
# Returns the current marker path invisibly when a full fresh cohort advances;
# a pilot, preview or explicit replay leaves the current marker unchanged.
publish_context_switch_snapshot <- function(resolved, prepared) {
  if (resolved$request$preview || !is.null(resolved$request$pilot) || !is.null(resolved$snapshot_dir)) {
    return(invisible(NULL))
  }
  marker <- file.path(resolved$cohort_root, "CURRENT_SNAPSHOT")
  if (is.null(prepared$directory) || !file.exists(file.path(prepared$directory, "complete.rds"))) {
    stop("Cannot publish an incomplete cohort snapshot.", call. = FALSE)
  }
  prior <- current_context_switch_snapshot(resolved$cohort_root)
  if (identical(prior, prepared$directory)) return(invisible(marker))
  if (is.null(prior) && identical(resolved$request$cohort, "exploratory")) prior <- context_switch_historical_preset()$directory
  if (!identical(prior, resolved$previous_dir)) stop("The current cohort snapshot changed during publication.", call. = FALSE)
  read_context_switch_stage_member(prepared$directory, "snapshot.rds")
  verify_context_switch_snapshot_files(prepared$directory, prepared$frozen_sha256)
  pending <- tempfile(".current-snapshot-", tmpdir = resolved$cohort_root)
  on.exit(unlink(pending))
  writeLines(prepared$directory, pending)
  if (!file.rename(pending, marker)) stop("Could not advance the current cohort snapshot.", call. = FALSE)
  invisible(marker)
}
