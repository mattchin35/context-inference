# Collect existing whole-session choice counts and verify ambiguous cells.

.choice_counts_file <- NULL
for (.choice_frame in rev(sys.frames())) {
  if (!is.null(.choice_frame$ofile)) {
    .choice_counts_file <- normalizePath(.choice_frame$ofile, mustWork = TRUE)
    break
  }
}
.choice_counts_root <- dirname(dirname(dirname(.choice_counts_file)))
source(file.path(dirname(.choice_counts_file), "run_tts_cv.R"), local = TRUE)
rm(.choice_frame, .choice_counts_file)

# Args: roster data.frame(n,3+) with character mouse, session, input_csv paths
# and optional resolved persistence_summary/detail and accuracy_summary/detail;
# cached optional previous result from this function; roster_sha256 optional
# pinned roster digest; workers positive integer. Returns keyed counts (27 rows
# per session), a per-file manifest (2 rows per session), and a collector
# identity. Counts and positions are dimensionless. Unavailable counts are NA.
collect_choice_counts <- function(roster, cached = NULL, roster_sha256 = NULL, workers = 1L) {
  validate_tts_cv_roster(roster)
  validate_tts_cv_columns(roster, "input_csv", "choice roster")
  validate_tts_cv_ids(roster$input_csv, "choice input_csv")
  if (!nrow(roster) || any(!startsWith(roster$input_csv, "/"))) {
    stop("Choice roster requires scoped sessions and absolute input_csv paths.", call. = FALSE)
  }
  outcomes <- c("switch_persistence", "post_first_correct_accuracy")
  manifest <- roster[rep(seq_len(nrow(roster)), each = 2L), c("mouse", "session", "input_csv")]
  rownames(manifest) <- NULL
  manifest$outcome <- rep(outcomes, times = nrow(roster))
  manifest$summary_path <- choice_outcome_paths(manifest, roster, "summary")
  manifest$detail_path <- choice_outcome_paths(manifest, roster, "detail")
  manifest$summary_sha256 <- choice_file_digests(manifest$summary_path)
  manifest$detail_checked <- FALSE
  manifest$detail_sha256 <- NA_character_
  identity <- list(version = "choice_counts_v1", roster_sha256 = roster_sha256,
    sources = tts_cv_sha256(.choice_counts_root, c("src/Rcode/context_switch_choice_counts.R",
      "src/behavior_analysis/verify_context_switch_choice_counts.py",
      "src/behavior_analysis/switch_persistence.py", "src/behavior_analysis/project_utils.py")),
    scoped_keys = manifest[, c("mouse", "session", "outcome", "summary_path", "detail_path")])
  reuse <- is.list(cached) && identical(cached$identity, identity)
  if (reuse) {
    checked <- cached$manifest$detail_checked
    manifest$detail_checked <- checked
    manifest$detail_sha256[checked] <- choice_file_digests(manifest$detail_path[checked])
  }

  counts <- vector("list", nrow(manifest))
  refresh <- rep(TRUE, nrow(manifest))
  for (index in seq_len(nrow(manifest))) {
    entry <- manifest[index, , drop = FALSE]
    if (reuse && identical(entry, cached$manifest[index, , drop = FALSE])) {
      counts[[index]] <- cached$counts[cached$counts$session == entry$session &
                                      cached$counts$outcome == entry$outcome, , drop = FALSE]
      refresh[index] <- FALSE
    }
  }
  # Each worker handles the two outcome files from one session in sequence.
  jobs <- split(which(refresh), manifest$session[refresh])
  # Input: manifest row indices for one session. Returns per-outcome counts.
  collect_session <- function(indices) lapply(indices, function(index) collect_one_choice_summary(manifest[index, , drop = FALSE]))
  results <- if (workers > 1L && length(jobs) > 1L && .Platform$OS.type != "windows") {
    parallel::mclapply(jobs, collect_session, mc.cores = min(workers, length(jobs)), mc.set.seed = FALSE)
  } else lapply(jobs, collect_session)
  for (job in seq_along(jobs)) {
    if (inherits(results[[job]], "try-error") || length(results[[job]]) != length(jobs[[job]])) {
      stop("Choice collection failed for ", names(jobs)[job], ": ", as.character(results[[job]]), call. = FALSE)
    }
    for (item in seq_along(jobs[[job]])) {
      index <- jobs[[job]][item]
      result <- results[[job]][[item]]
      entry <- manifest[index, , drop = FALSE]
      manifest$detail_checked[index] <- result$detail_checked
      manifest$detail_sha256[index] <- result$detail_sha256
      counts[[index]] <- cbind(entry[rep(1L, nrow(result$counts)), c("mouse", "session", "outcome")],
                               result$counts)
    }
  }
  counts <- do.call(rbind, counts)
  rownames(counts) <- NULL
  checked <- manifest$detail_checked
  if (!identical(manifest$summary_sha256, choice_file_digests(manifest$summary_path)) ||
      !identical(manifest$detail_sha256[checked], choice_file_digests(manifest$detail_path[checked]))) {
    stop("A choice source changed during collection. Retry with stable files.", call. = FALSE)
  }
  list(counts = counts, manifest = manifest, identity = identity)
}

# Inputs: one path row per session, its optional resolved column name and a
# conventional filename suffix. Returns one absolute path per row (or NA for
# a missing resolved source). The legacy suffix is used only without a column.
choice_session_paths <- function(roster, column, suffix) {
  if (!column %in% names(roster)) return(file.path(dirname(roster$input_csv), paste0(roster$session, suffix)))
  paths <- as.character(roster[[column]])
  paths[!nzchar(paths)] <- NA_character_
  if (any(!startsWith(paths[!is.na(paths)], "/"))) {
    stop("Resolved source paths must be absolute: ", column, call. = FALSE)
  }
  paths
}

# Inputs: an outcome manifest with mouse/session/outcome, its owning session
# roster and either "summary" or "detail". Returns paths in manifest order.
choice_outcome_paths <- function(manifest, roster, kind) {
  owner <- c("mouse", "session")
  index <- match(do.call(paste, c(manifest[owner], sep = "\r")),
                 do.call(paste, c(roster[owner], sep = "\r")))
  suffix <- if (kind == "summary") "_summary.csv" else "_trials.csv"
  persistence <- choice_session_paths(roster, paste0("persistence_", kind), paste0("_switch_persistence", suffix))
  accuracy <- choice_session_paths(roster, paste0("accuracy_", kind), paste0("_post_first_correct_accuracy", suffix))
  ifelse(manifest$outcome == "switch_persistence", persistence[index], accuracy[index])
}

# Args: absolute character file paths. Returns SHA-256 values aligned to input,
# with NA for absent sources.
choice_file_digests <- function(paths) {
  exists <- file.exists(paths) & !dir.exists(paths)
  hashes <- rep(NA_character_, length(paths))
  if (any(exists)) hashes[exists] <- unname(tts_cv_sha256("/", substring(paths[exists], 2L)))
  hashes
}

# Args: one source manifest row. Returns a count grid and optional detail digest.
collect_one_choice_summary <- function(entry) {
  persistence <- entry$outcome == "switch_persistence"
  window <- if (persistence) 1:4 else 0:4
  strata <- if (persistence) c("combined","L_to_R","R_to_L") else c("combined","left","right")
  expected <- expand.grid(position = window, stratum = strata, stringsAsFactors = FALSE)
  if (is.na(entry$summary_sha256)) {
    return(list(counts = transform(expected, successes = NA_integer_, blocks = NA_integer_,
      source_status = "unavailable", reason = "Missing summary file."),
      detail_checked = FALSE, detail_sha256 = NA_character_))
  }
  schema <- if (persistence) c("switch_group", "choice_trial_after_switch", "n_stay", "n_blocks") else
    c("correct_group", "choice_trial_after_first_correct", "n_correct", "n_blocks")
  count_names <- c("stratum", "position", "successes", "blocks")
  raw <- read_tts_cv_csv(entry$summary_path, setNames(c("character", rep("numeric", 3L)), schema))
  raw <- setNames(raw[schema], count_names)
  validate_choice_count_rows(raw, strata, window[1L], entry$summary_path)
  limit <- max(window, raw$position) + as.integer(persistence)
  grid <- expand.grid(position = seq.int(window[1L], limit), stratum = strata, stringsAsFactors = FALSE)
  raw_keys <- choice_cell_keys(raw)
  index <- match(choice_cell_keys(grid), raw_keys)
  reported <- !is.na(index)
  grid$successes <- as.integer(raw$successes[index])
  grid$blocks <- as.integer(raw$blocks[index])
  grid$successes[!reported] <- grid$blocks[!reported] <- 0L
  flagged <- flag_choice_count_cells(grid, reported, persistence)
  grid$source_status <- ifelse(reported, "summary", "verified_zero")
  grid$reason <- ""
  detail_sha256 <- NA_character_
  if (any(flagged)) {
    detail_sha256 <- choice_file_digests(entry$detail_path)
    detail <- tryCatch(read_verified_choice_counts(entry, strata, window[1L], detail_sha256), error = identity)
    if (!inherits(detail, "error")) {
      detail_index <- match(choice_cell_keys(grid), choice_cell_keys(detail))
      checked_blocks <- as.integer(detail$blocks[detail_index])
      checked_successes <- as.integer(detail$successes[detail_index])
      checked_blocks[is.na(detail_index)] <- checked_successes[is.na(detail_index)] <- 0L
      intact <- reported & !flagged
      if (any(grid$blocks[intact] != checked_blocks[intact] |
              grid$successes[intact] != checked_successes[intact])) {
        detail <- simpleError("Trial detail differs from summary at undisputed positions.")
      } else {
        original <- ifelse(reported[flagged], paste(grid$successes[flagged], grid$blocks[flagged], sep = "/"), "omitted")
        replacement <- paste(checked_successes[flagged], checked_blocks[flagged], sep = "/")
        grid$blocks[flagged] <- checked_blocks[flagged]
        grid$successes[flagged] <- checked_successes[flagged]
        grid$source_status[flagged] <- "verified_detail"
        grid$reason[flagged] <- paste("Disputed summary cell verified against trial detail.",
                                     "Summary", original, "detail", replacement)
      }
    }
    if (inherits(detail, "error")) {
      grid$blocks[flagged] <- grid$successes[flagged] <- NA_integer_
      grid$source_status[flagged] <- "unavailable"
      grid$reason[flagged] <- conditionMessage(detail)
    }
  }
  list(counts = grid[grid$position %in% window, ], detail_checked = any(flagged),
       detail_sha256 = detail_sha256)
}

# Args: table with stratum and position. Returns one unambiguous key per row.
choice_cell_keys <- function(table) paste(table$stratum, table$position, sep = "\r")

# Args: keyed source table, allowed stratum strings and first choice index,
# plus a source label. Returns NULL or rejects malformed IDs and counts.
validate_choice_count_rows <- function(table, strata, first, label) {
  num <- c("position", "successes", "blocks")
  validate_tts_cv_columns(table, c("stratum", num), label)
  if (anyDuplicated(choice_cell_keys(table))) stop("Duplicate stratum/position in ", label, call. = FALSE)
  if (any(!table$stratum %in% strata) ||
      !all(vapply(table[num], function(values) is.numeric(values) &&
                  all(is.finite(values) & values == floor(values) & values <= .Machine$integer.max),
                  logical(1))) ||
      any(table$position < first | table$successes < 0 | table$successes > table$blocks)) {
    stop("Invalid group, choice position or count in ", label, call. = FALSE)
  }
  invisible(NULL)
}

# Args: complete stratum/position grid with candidate zeros, logical original-
# row mask, and outcome flag. Returns logical rows requiring trial verification.
flag_choice_count_cells <- function(grid, reported, persistence) {
  flagged <- !persistence & ((!reported & grid$position <= 4L) | invalid_accuracy_anchor(grid))
  for (rows in split(seq_len(nrow(grid)), grid$stratum)) {
    rows <- rows[order(grid$position[rows])]
    positive <- rows[grid$blocks[rows] > 0]
    if (length(positive)) flagged[rows[!reported[rows] & rows < max(positive)]] <- TRUE
    before <- head(rows, -1L)
    after <- tail(rows, -1L)
    bad <- if (persistence) grid$blocks[after] != grid$successes[before] else
      grid$blocks[after] > grid$blocks[before]
    if (any(bad)) {
      both_reported <- reported[before] & reported[after]
      flagged[before[bad & (!reported[before] | both_reported)]] <- TRUE
      flagged[after[bad & (!reported[after] | both_reported)]] <- TRUE
    }
  }
  for (rows in split(seq_len(nrow(grid)), grid$position)) {
    combined <- grid$stratum[rows] == "combined"
    columns <- c("blocks", "successes")
    if (any(unlist(grid[rows[combined], columns]) != colSums(grid[rows[!combined], columns]))) {
      affected <- if (any(!reported[rows])) rows[!reported[rows]] else rows
      flagged[affected] <- TRUE
    }
  }
  flagged
}

# Input: keyed accuracy counts. Returns a logical mask for invalid position-0
# rows. A first-correct anchor contributes one success per supported block.
invalid_accuracy_anchor <- function(counts) counts$position == 0L & counts$successes != counts$blocks

# Args: source manifest entry, allowed strata, first choice index and matching
# trial file digest. Returns canonical detail counts from the read-only Python CLI.
read_verified_choice_counts <- function(entry, strata, first, digest) {
  if (is.na(digest)) stop("Missing trial detail for disputed counts.", call. = FALSE)
  uv <- Sys.which("uv")
  if (!nzchar(uv)) stop("uv is required to verify disputed counts.", call. = FALSE)
  errors <- tempfile("choice_verifier_")
  on.exit(unlink(errors))
  args <- c("--no-cache", "--offline", "--directory", shQuote(.choice_counts_root), "run", "--no-sync",
    "python", "-B", "-m", "src.behavior_analysis.verify_context_switch_choice_counts",
    shQuote(entry$outcome), shQuote(entry$detail_path))
  result <- suppressWarnings(system2(uv, args, stdout = TRUE, stderr = errors))
  if (!is.null(attr(result, "status"))) {
    stop("Could not verify trial detail: ", paste(readLines(errors, warn = FALSE), collapse = " "), call. = FALSE)
  }
  table <- utils::read.csv(text = result, colClasses = c("character", rep("numeric", 3L)),
                            stringsAsFactors = FALSE)
  validate_choice_count_rows(table, strata, first, entry$detail_path)
  if (first == 0L && any(invalid_accuracy_anchor(table))) {
    stop("Trial detail has an incorrect first-correct anchor.", call. = FALSE)
  }
  table
}
