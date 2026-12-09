# Compute an explicit SAC TTS cohort; source to use the functions without runs.
.tts_batch_script <- NULL
for (.tts_batch_frame in rev(sys.frames())) {
  if (!is.null(.tts_batch_frame$ofile)) {
    .tts_batch_script <- .tts_batch_frame$ofile
    break
  }
}
if (is.null(.tts_batch_script)) {
  .tts_batch_script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
}
source(file.path(dirname(normalizePath(.tts_batch_script, mustWork = TRUE)), "run_tts_session.R"), local = TRUE)
rm(.tts_batch_script, .tts_batch_frame)

# Discover only latent-inference session block CSVs for the explicit mouse set.
# Args: data_root character(1), mice character vector, dates NULL or ISO date
#   strings (YYYY-MM-DD). Paths/date labels have filesystem/calendar units.
# Returns: data.frame(n_sessions,4): mouse,session,input_csv,date; sorted by mouse
#   and session. Canonical identities come from CSV metadata, not folder guesses.
#   Multiple block CSVs in one session directory or duplicate identities error.
discover_tts_sessions <- function(data_root,
                                  mice = c("CT016", "CT017", "CT019", "CT020", "CT021", "CT022", "CT023", "CT024", "CT025"),
                                  dates = NULL) {
  data_root <- tts_absolute_path(data_root, must_exist = TRUE)
  rows <- list()
  for (mouse in mice) {
    directory <- file.path(data_root, mouse)
    if (!dir.exists(directory)) next
    candidates <- list.dirs(directory, recursive = FALSE, full.names = TRUE)
    candidates <- candidates[grepl("_latent_inference$", basename(candidates))]
    for (session_dir in candidates) {
      date_digits <- substr(basename(session_dir), nchar(mouse) + 2L, nchar(mouse) + 9L)
      date <- paste(substr(date_digits, 1, 4), substr(date_digits, 5, 6), substr(date_digits, 7, 8), sep = "-")
      if (!is.null(dates) && !date %in% dates) next
      paths <- list.files(file.path(session_dir, "processed"), pattern = "_block_performance[.]csv$", full.names = TRUE)
      # HMM annotations are derived outputs, not alternative primary block inputs.
      paths <- paths[!grepl("_(dynamax_exemplar_hmm|exemplar_likelihood_hmm)_block_performance[.]csv$", basename(paths))]
      if (!length(paths)) next
      if (length(paths) != 1L) stop("Ambiguous multiple block CSVs in ", session_dir)
      identity <- read_tts_csv_identity(paths)
      if (identity$mouse != mouse) stop("Mouse manifest/CSV identity mismatch: ", paths)
      rows[[length(rows) + 1L]] <- data.frame(mouse = mouse, session = identity$session,
                                              input_csv = normalizePath(paths), date = date,
                                              stringsAsFactors = FALSE)
    }
  }
  if (!length(rows)) return(data.frame(mouse = character(), session = character(), input_csv = character(), date = character()))
  table <- do.call(rbind, rows)
  if (anyDuplicated(table$session)) stop("Duplicate discovered session identifiers.")
  table <- table[order(table$mouse, table$session), , drop = FALSE]
  rownames(table) <- NULL
  table
}

# Run session-level computations, collect saved results, and fit M1-M4 once.
#
# Args:
#   session_paths: data.frame(n_sessions,3+) with mouse,session,input_csv; identities
#     must match the input CSVs. These are explicit selections, not inferred filters.
#   output_root: character(1) cohort artifact parent directory. Individual session
#     results remain under dirname(input_csv)/sac_tts, beside their source data.
#   seed/alpha/min_valid_blocks/analysis_version/rerun/dry_run: as run_tts_session.
#   workers: NULL (min of sessions and available cores) or positive integer scalar;
#     parallelize sessions only. Session seeds follow sorted mouse/session order.
# Returns:
#   character(1) cohort result directory; dry_run returns list(session_paths,
#   output_root,workers,seed) and creates no artifacts. Cohort result combines
#   session tables/CV, retains sessions and result paths, and adds population
#   models/comparisons/predictions plus explicit exemplar predictions.
run_tts_batch <- function(session_paths, output_root, seed = 12345, alpha = 0.5,
                          min_valid_blocks = 5L, analysis_version = "sac_tts_v1",
                          workers = NULL, rerun = FALSE, dry_run = FALSE) {
  paths <- validate_tts_session_paths(session_paths)
  output_root <- tts_absolute_path(output_root)
  if (is.null(workers)) {
    cores <- parallel::detectCores()
    workers <- min(nrow(paths), if (is.na(cores)) 1L else cores)
  }
  if (length(workers) != 1L || !is.finite(workers) || workers < 1 || workers != floor(workers)) stop("workers must be a positive integer.")
  workers <- min(workers, nrow(paths))
  if (length(seed) != 1L || !is.finite(seed) || seed < 0 || seed != floor(seed) ||
      seed + nrow(paths) - 1 > .Machine$integer.max) stop("Invalid batch seed range.")
  if (isTRUE(dry_run)) return(list(session_paths = paths, output_root = output_root, workers = workers, seed = seed))
  cache_key <- tts_cache_metadata(paths$input_csv, analysis_version, seed, alpha, min_valid_blocks)
  cache_key$session_manifest <- paths[, c("mouse", "session", "input_csv"), drop = FALSE]
  if (!isTRUE(rerun)) {
    cached <- find_tts_cached_result(output_root, cache_key)
    if (!is.null(cached)) return(cached)
  }
  directory <- tts_new_run_directory(output_root, "cohort")
  started <- proc.time()[["elapsed"]]
  result <- tryCatch({
    directories <- parallel::mclapply(seq_len(nrow(paths)), run_tts_manifest_session,
                                       paths = paths, seed = seed, alpha = alpha,
                                       min_valid_blocks = min_valid_blocks, analysis_version = analysis_version,
                                       rerun = rerun, mc.cores = workers, mc.set.seed = FALSE,
                                       mc.allow.recursive = FALSE)
    failed <- vapply(directories, inherits, logical(1), what = "try-error")
    if (any(failed)) stop("Session worker failed: ", paste(unlist(directories[failed]), collapse = "; "))
    paths$result_dir <- unlist(directories, use.names = FALSE)
    sessions <- lapply(paths$result_dir, load_tts_results)
    names(sessions) <- paths$session
    combine_tts_sessions(sessions, paths)
  }, error = identity)
  elapsed <- proc.time()[["elapsed"]] - started
  if (inherits(result, "error")) {
    write_tts_failure_log(directory, result, cache_key, elapsed)
    stop(result)
  }
  result <- add_tts_run_metadata(result, cache_key, elapsed)
  save_tts_results(result, directory)
}

# Read authoritative identity metadata from the first CSV row (not its filename).
# Args: input_csv character(1). Returns list(mouse,session), character scalars.
# Full-table identity/duplicate checks still occur during scientific preparation.
read_tts_csv_identity <- function(input_csv) {
  row <- utils::read.csv(input_csv, nrows = 1L, stringsAsFactors = FALSE)
  if (nrow(row) != 1L) stop("Session CSV has no block rows: ", input_csv)
  list(mouse = resolve_tts_identity(row, c("mouse", "source_mouse"), "mouse"),
       session = resolve_tts_identity(row, c("session", "source_session_id", "session_id"), "session", "session_ID"))
}

# Validate and sort an explicit session-path manifest without writing outputs.
# Args: paths data.frame(n,3+) with mouse,session,input_csv.
# Returns: sorted data.frame with absolute paths and unchanged extra metadata.
validate_tts_session_paths <- function(paths) {
  required <- c("mouse", "session", "input_csv")
  if (!is.data.frame(paths) || !all(required %in% names(paths)) || !nrow(paths)) stop("session_paths requires nonempty mouse/session/input_csv rows.")
  for (column in required) {
    paths[[column]] <- as.character(paths[[column]])
    if (anyNA(paths[[column]]) || any(!nzchar(paths[[column]]))) stop("Missing manifest ", column)
  }
  paths$input_csv <- normalizePath(paths$input_csv, mustWork = TRUE)
  if (anyDuplicated(paths$session) || anyDuplicated(paths$input_csv)) stop("Duplicate manifest sessions or input CSVs.")
  for (index in seq_len(nrow(paths))) {
    identity <- read_tts_csv_identity(paths$input_csv[index])
    if (identity$mouse != paths$mouse[index] || identity$session != paths$session[index]) {
      stop("Session manifest/CSV identity mismatch: ", paths$input_csv[index])
    }
  }
  paths <- paths[order(paths$mouse, paths$session), , drop = FALSE]
  rownames(paths) <- NULL
  paths
}

# Compute one manifest row; a named worker with an explicit deterministic seed.
# Args: index integer(1), paths validated data.frame, other controls as runner.
# Returns: character(1) saved session directory. All numeric units remain trials.
run_tts_manifest_session <- function(index, paths, seed, alpha, min_valid_blocks, analysis_version, rerun) {
  run_tts_session(paths$input_csv[index], file.path(dirname(paths$input_csv[index]), "sac_tts"),
                   seed = seed + index - 1L, alpha = alpha, min_valid_blocks = min_valid_blocks,
                   analysis_version = analysis_version, rerun = rerun)
}

# Collect aligned session results and add population/exemplar computations.
# Args: sessions named list of result lists, paths data.frame with result_dir.
# Returns: cohort named list; numeric tables keep original trials/reward units.
combine_tts_sessions <- function(sessions, paths) {
  result <- list()
  for (name in c("blocks", "audit", "parameters", "predictions", "status")) {
    result[[name]] <- bind_tts_session_tables(lapply(sessions, `[[`, name))
  }
  result$cv <- list()
  for (component in c("folds", "curves")) {
    result$cv[[component]] <- do.call(rbind, lapply(sessions, tts_session_cv_table, component = component))
  }
  result$sessions <- sessions
  result$session_paths <- paths
  result$population <- fit_population_tts(result$blocks)
  result$population$predictions <- predict_population_tts(result$population, result$blocks)
  result$exemplars <- default_tts_exemplars()
  result$exemplar_predictions <- predict_tts_exemplars(result$blocks, result$exemplars)
  result$meta <- list(generator = "run_tts_batch", analysis_version = "sac_tts_v1",
                      units = c(tts = "trials", nrew = "rewarded trials", residual_sd = "trials"),
                      session_seeds = stats::setNames(vapply(sessions, tts_session_seed, numeric(1)), paths$session),
                      rows = "original session-local identities; session initial blocks excluded")
  result
}

# Bind session tables with differing optional source columns, without losing rows.
# Args: tables list of data.frames (n_session_rows,p_session). Shared scientific
#   columns already use the fitting contract's types and trials/rewarded units.
# Returns: data.frame(sum(n_session_rows),union(p_session)), in original table/row
#   order. Column order follows first appearance. Missing optional values receive
#   typed NA from the first table containing that column, preserving factor levels
#   and numeric types rather than introducing character/logical placeholders.
bind_tts_session_tables <- function(tables) {
  columns <- unique(unlist(lapply(tables, names), use.names = FALSE))
  for (column in columns) {
    for (index in seq_along(tables)) {
      if (column %in% names(tables[[index]])) {
        prototype <- tables[[index]][[column]]
        break
      }
    }
    for (index in seq_along(tables)) {
      if (!column %in% names(tables[[index]])) {
        tables[[index]][[column]] <- prototype[rep(NA_integer_, nrow(tables[[index]]))]
      }
    }
  }
  for (index in seq_along(tables)) tables[[index]] <- tables[[index]][, columns, drop = FALSE]
  do.call(rbind, tables)
}

# Add session/mouse identity to an existing session CV component table.
# Args: result session list, component character(1): folds/curves.
# Returns: data.frame(n_cv,p+2), original block IDs/MSE trial-squared units.
tts_session_cv_table <- function(result, component) {
  table <- result$cv[[component]]
  table$mouse <- rep(result$audit$mouse[1], nrow(table))
  table$session <- rep(result$audit$session[1], nrow(table))
  table
}

# Read a scalar CV seed from one saved session result, no physical units.
# Args: result session list. Returns numeric(1).
tts_session_seed <- function(result) as.numeric(result$meta$seed)

# Editable cohort configuration and simple command-line execution boundary.
# Input: none; reads commandArgs(TRUE). Returns invisible result path/plan list.
main_tts_batch <- function() {
  config <- list(data_root = "/home/matt/Documents/EXPERIMENTS/contextProjectData",
                 mice = c("CT016", "CT017", "CT019", "CT020", "CT021", "CT022", "CT023", "CT024", "CT025"),
                 dates = NULL, seed = 12345, alpha = 0.5, min_valid_blocks = 5L,
                 analysis_version = "sac_tts_v1", workers = NULL)
  options <- tts_cli_options(commandArgs(TRUE))
  if (!is.null(options$data_root)) config$data_root <- options$data_root
  if (!is.null(options$seed)) config$seed <- as.numeric(options$seed)
  if (!is.null(options$workers)) config$workers <- as.numeric(options$workers)
  if (!is.null(options$dates)) config$dates <- strsplit(options$dates, ",", fixed = TRUE)[[1]]
  paths <- discover_tts_sessions(config$data_root, config$mice, config$dates)
  output <- if (is.null(options$output_root)) file.path(config$data_root, "cross_mouse_analysis", "sac_tts") else options$output_root
  result <- run_tts_batch(paths, output, config$seed, config$alpha, config$min_valid_blocks,
                          config$analysis_version, config$workers, options$rerun, options$dry_run)
  print(result)
  invisible(result)
}

if (sys.nframe() == 0L) main_tts_batch()
