# Exercise the public CLI using synthetic recordings and no precomputed runs.

# Args: scratch data root, full session ID and whether this owner has usable
# block inputs, is fast, and skips an attempt in the first switched block.
# Writes owning CSVs and a recording log. IDs are zero-based; times are seconds.
# Returns the processed directory path invisibly.
write_rerun_recording <- function(root, session, has_blocks = TRUE, fast = FALSE, skip = FALSE) {
  mouse <- sub("_.*", "", session)
  date <- gsub("-", "", substr(session, nchar(mouse) + 2L, nchar(mouse) + 11L))
  folder <- file.path(root, mouse, paste0(mouse, "_", date, "_latent_inference"))
  processed <- file.path(folder, "processed")
  recording <- file.path(folder, "rpi", session)
  stopifnot(dir.create(processed, recursive = TRUE), dir.create(recording, recursive = TRUE))
  writeLines("synthetic task recording", file.path(recording, paste0(session, ".log")))
  prefix <- file.path(processed, session)
  block <- if (has_blocks) 0:32 else 0L
  side <- block %% 2L
  # Cross reward amounts with both sides and both TTS levels. Each session
  # has within-side variation and enough rows for both held-out designs.
  nrew <- c(NA_integer_, rep(rep(1:4, each = 4L), 2L))[seq_along(block)]
  tts <- c(0L, (if (fast) 1L else 7L) + rep(rep(0:1, each = 2L), 8L))[seq_along(block)]
  # Give the tuned path a small nonzero slope while keeping both rules' slope
  # limits satisfied. All predictors being orthogonal to TTS gives no path.
  high_reward <- nrew %in% 4L & (block %% 4L) %in% c(0L, 3L)
  tts[high_reward] <- tts[high_reward] + 1L
  raw <- lapply(seq_along(block), function(i) {
    current <- side[i]
    action <- c(rep(1L - current, tts[i]), current, if (skip && i == 2L) "no_choice",
                current, current, if (fast || i %% 3L == 0L) current else 1L - current, rep(current, 3L))
    correct <- ifelse(action == "no_choice", NA, as.integer(action == current))
    reward <- integer(length(action))
    n_rewards <- if (i == length(block)) 1L else nrew[i + 1L]
    reward[tail(which(correct == 1L), n_rewards)] <- 1L
    data.frame(session_ID = session, cur_block = block[i], state = c("right_patch", "left_patch")[current + 1L],
      state_int = current, action = action, correct = correct, reward = reward,
      trial_outcome = ifelse(action == "no_choice", "no_choice", "choice"),
      experimenter_reward_given = 0L)
  })
  trials <- do.call(rbind, raw)
  trials$cur_trial <- seq_len(nrow(trials)) - 1L
  trials$start_time <- 1781000000 + trials$cur_trial
  delay <- if (fast) .24 else .38
  if (mouse == "ZB883") delay <- delay + if (fast) .08 else .13
  trials$choice_time <- trials$start_time + ifelse(trials$action == "no_choice", NA,
    delay + (trials$cur_trial %% 11L) / 80)
  utils::write.csv(trials, paste0(prefix, "_trials.csv"), row.names = FALSE)
  if (has_blocks) {
    blocks <- data.frame(mouse = mouse, session = session, block_ix = block,
      block_type = c("right_uncued", "left_uncued")[side + 1L], trials_to_correct = tts, prev_n_rewarded = nrew)
    utils::write.csv(blocks, paste0(prefix, "_block_performance.csv"), row.names = FALSE)
    utils::write.csv(trials, paste0(prefix, "_augmented_trials.csv"), row.names = FALSE)
  }
  invisible(processed)
}

# Args: CLI arguments and optional regex expected on failure. Runs Rscript in
# the normal public entry point. Returns combined output as character lines.
call_rerun_cli <- function(args, failure = NULL) {
  script <- "src/Rcode/run_context_switch_rerun.R"
  if (!file.exists(script)) stop("Missing context-switch rerun CLI.", call. = FALSE)
  output <- suppressWarnings(system2(file.path(R.home("bin"), "Rscript"),
    shQuote(c("--vanilla", script, args)), stdout = TRUE, stderr = TRUE))
  status <- attr(output, "status")
  if (is.null(failure) && !is.null(status)) stop(paste(output, collapse = "\n"), call. = FALSE)
  if (!is.null(failure) && (is.null(status) || !any(grepl(failure, output, ignore.case = TRUE)))) {
    stop("Expected CLI failure for ", failure, "\n", paste(output, collapse = "\n"), call. = FALSE)
  }
  output
}

# Args: directory and file basename, defaulting to report pointers. Returns
# checksums named by absolute paths to track updates without reading scans twice.
rerun_file_hashes <- function(directory, filename = "LATEST.md") {
  paths <- list.files(directory, recursive = TRUE, full.names = TRUE, all.files = TRUE)
  tools::md5sum(paths[basename(paths) == filename])
}

# Args: Markdown file. Returns relative or absolute link targets.
rerun_md_links <- function(path) {
  lines <- readLines(path, warn = FALSE)
  match <- regmatches(lines, gregexpr("\\[[^]]*\\]\\([^)]+\\)", lines))
  sub("^.*\\(([^)]+)\\)$", "\\1", unlist(match, use.names = FALSE))
}

# Args: report link targets and their containing Markdown file. Returns decoded
# absolute paths where targets exist, or NA for broken links.
resolve_rerun_links <- function(links, markdown) {
  links <- utils::URLdecode(links)
  relative <- !startsWith(links, "/")
  links[relative] <- file.path(dirname(markdown), links[relative])
  result <- rep(NA_character_, length(links))
  existing <- file.exists(links)
  result[existing] <- normalizePath(links[existing], mustWork = TRUE)
  result
}

# Args: paths to a rendered Markdown report and the original CV diagnostics CSV.
# Checks the diagnostics link and its placement outside the model table.
# Returns invisible NULL.
check_rerun_cv_diagnostic_link <- function(path, diagnostics) {
  links <- rerun_md_links(path)
  link <- links[grepl("diagnostics[.]csv$", links)]
  stopifnot(length(link) == 1L, !startsWith(link, "/"), !startsWith(link, "../"),
            identical(unname(tools::md5sum(resolve_rerun_links(link, path))),
                      unname(tools::md5sum(diagnostics))))
  lines <- readLines(path, warn = FALSE)
  link_line <- which(grepl(paste0("](", link, ")"), lines, fixed = TRUE))
  stopifnot(length(link_line) == 1L, link_line > 1L, !nzchar(lines[link_line - 1L]))
  invisible(NULL)
}

# Args: directory with one new report and its full reference rule string.
# Checks on-disk graphics, Markdown links and explicit numerical provenance.
# Returns the saved rerun data used by render-only.
read_rerun_report <- function(directory, reference) {
  report <- file.path(directory, "REPORT.md")
  links <- rerun_md_links(report)
  paths <- resolve_rerun_links(links, report)
  stopifnot(length(paths) > 0L, !anyNA(paths), file.exists(file.path(directory, "complete.rds")),
            file.exists(file.path(directory, "sources.csv")))
  png <- paths[grepl("[.]png$", paths)]
  stopifnot(length(png) > 0L, all(file.info(png)$size > 8L), !any(startsWith(links[grepl("[.]png$", paths)], "/")))
  signature <- as.raw(c(137, 80, 78, 71, 13, 10, 26, 10))
  for (file in png) stopifnot(identical(readBin(file, "raw", 8L), signature))
  saved <- readRDS(file.path(directory, "run.rds"))
  stopifnot(identical(saved$request$reference, reference), dir.exists(saved$snapshot$directory),
            length(saved$stages$rules) > 0L)
  if (saved$scope$type == "cohort") {
    choice_figures <- c("choice_comparison_cohort.png", "choice_comparison_cohort_ci.png")
    stopifnot(all(choice_figures %in% links))
    inventory <- utils::read.csv(file.path(directory, "sources.csv"))
    stopifnot(any(inventory$asset == choice_figures[2L] & basename(inventory$input_path) == "cohort_estimates.csv"))
  }
  saved
}

# Args: report directories from before plus cohort root. Returns the one new
# published directory whose report and rerender input are both present.
new_rerun_directory <- function(before, cohort) {
  manifests <- list.files(cohort, pattern = "^run[.]rds$", recursive = TRUE, full.names = TRUE)
  candidates <- setdiff(dirname(manifests), before)
  candidates <- candidates[file.exists(file.path(candidates, "REPORT.md"))]
  if (length(candidates) != 1L) stop("Expected one new report run; received ", paste(candidates, collapse = ", "))
  candidates
}

# Args: saved report configuration and exact rule string. Returns recorded
# exposure positions, keyed by full session ID, used in the timeline.
rerun_exposure_points <- function(saved, rule) {
  path <- file.path(saved$stages$rules[[rule]]$order, "session_order_summary.rds")
  readRDS(path)$session_points
}

# Args: none. Creates synthetic sources, exercises fresh/replay/pilot/refresh
# and renders the archive with the input recordings inaccessible. Returns NULL.
test_context_switch_rerun_cli <- function() {
  dir.create(".cache", showWarnings = FALSE)
  root <- tempfile("rerun CLI ", tmpdir = ".cache")
  stopifnot(dir.create(root))
  root <- normalizePath(root)
  on.exit(unlink(root, recursive = TRUE))
  ids <- c("ZA882_2026-06-01_130000", "ZA882_2026-06-02_130000", "ZB883_2026-06-01_130000",
           "ZB883_2026-06-02_130000", "ZC884_2026-06-02_120000")
  folders <- vapply(seq_along(ids), function(i) write_rerun_recording(root, ids[i], i < 5L,
    i %in% c(2L, 4L), i == 2L), character(1))
  rules_file <- file.path(root, "rule definitions.csv")
  rules <- data.frame(rule_id = "test_rule", rule_version = c("2", "1"),
    abs_slope_limit = c(.25, .5), slope_inclusive = c(TRUE, FALSE),
    location_field = c("median_tts", "A"), location_limit = c(12, 4),
    spread_field = c("pct_tts_gt5", "residual_iqr"), spread_limit = c(100, 3))
  utils::write.csv(rules, rules_file, row.names = FALSE)
  reference <- "test_rule@1"
  alternative <- "test_rule@2"
  selectors <- c("--mice", "ZA882,ZB883,ZC884", "--from", "2026-06-01", "--to", "2026-06-02")
  base <- c("--cohort", "synthetic-workflow", "--data-root", root, "--rules-file", rules_file,
    "--reference", reference, "--compare", alternative, "--full", alternative)
  cohort <- file.path(root, "cross_mouse_analysis", "tts_criterion", "summary_figures", "synthetic-workflow")
  current <- file.path(cohort, "CURRENT_SNAPSHOT")
  before <- list.files(root, recursive = TRUE, all.files = TRUE, include.dirs = TRUE)
  stopifnot(!any(grepl("summary[.]csv$", before)))
  preview <- call_rerun_cli(c(base, selectors, "--preview"))
  stopifnot(all(vapply(ids, function(id) any(grepl(id, preview, fixed = TRUE)), logical(1))),
            identical(list.files(root, recursive = TRUE, all.files = TRUE, include.dirs = TRUE), before))
  call_rerun_cli(c(base, selectors))
  first_dir <- new_rerun_directory(character(), cohort)
  first <- read_rerun_report(first_dir, reference)
  first_report <- readLines(file.path(first_dir, "REPORT.md"), warn = FALSE)
  stopifnot(identical(readLines(current), first$snapshot$directory),
            length(grep("^## Figure [1-6]", first_report)) == 6L,
            length(grep("^## Supporting Figure S[12]", first_report)) == 2L,
            any(grepl("all seven", first_report, ignore.case = TRUE)),
            any(grepl(ids[5L], first_report, fixed = TRUE)),
            identical(first$example$met_session, ids[2L]), identical(first$example$unmet_session, ids[1L]),
            first$example$block_ix == 1L, first$example$next_choice_trial - first$example$anchor_trial == 2L,
            identical(first$example$post_omission_latency, FALSE))
  used_sources <- utils::read.csv(file.path(first_dir, "sources.csv"))
  stopifnot(any(startsWith(used_sources$panel_id, "4A") &
    startsWith(used_sources$input_path, first$stages$rules[[reference]]$order)))
  first_points <- rerun_exposure_points(first, reference)
  alternate_points <- rerun_exposure_points(first, alternative)
  stopifnot(setequal(first_points$session, ids),
            identical(as.character(first_points$label[match(ids, first_points$session)]),
              c("criterion-unmet", "criterion-met", "criterion-unmet", "criterion-met", "unavailable")),
            alternate_points$label[match(ids[1L], alternate_points$session)] == "criterion-met",
            any(grepl(alternative, unlist(lapply(list.files(first_dir, pattern = "^REPORT[.]md$", recursive = TRUE,
              full.names = TRUE), readLines)), fixed = TRUE)))
  generated <- list.files(folders[2L], pattern = "summary[.]csv$", recursive = TRUE, full.names = TRUE)
  stopifnot(length(generated) == 2L)
  original_latest <- rerun_file_hashes(cohort)
  stopifnot(length(original_latest) >= 1L)
  first_marker <- names(original_latest)[vapply(names(original_latest), function(marker) {
    file.path(first_dir, "REPORT.md") %in% resolve_rerun_links(rerun_md_links(marker), marker)
  }, logical(1))]
  stopifnot(length(first_marker) == 1L)

  # The same rule pair must link the CV diagnostics when all owners support CV.
  cv_cohort <- file.path(dirname(cohort), "synthetic-cv")
  cv_args <- base
  cv_args[match("--cohort", cv_args) + 1L] <- basename(cv_cohort)
  call_rerun_cli(c(cv_args, "--mice", "ZA882,ZB883", "--from", "2026-06-01", "--to", "2026-06-02"))
  cv_dir <- new_rerun_directory(character(), cv_cohort)
  cv_saved <- read_rerun_report(cv_dir, reference)
  diagnostics <- file.path(cv_saved$stages$cv, "diagnostics.csv")
  reports_with_cv <- file.path(c(cv_dir, file.path(cv_dir, "alternatives", alternative)), "REPORT.md")
  stopifnot(!is.null(cv_saved$stages$cv), file.exists(diagnostics))
  for (path in reports_with_cv) check_rerun_cv_diagnostic_link(path, diagnostics)

  # An earlier recorded session is still outside the selected date range.
  write_rerun_recording(root, "ZA882_2026-05-31_130000", has_blocks = FALSE)
  reports <- first_dir
  call_rerun_cli(base)
  replay_manifests <- list.files(cohort, pattern = "^run[.]rds$", recursive = TRUE, full.names = TRUE)
  reports <- union(reports, dirname(replay_manifests))
  latest <- resolve_rerun_links(rerun_md_links(first_marker), first_marker)
  replay <- read_rerun_report(dirname(latest[basename(latest) == "REPORT.md"])[1L], reference)
  stopifnot(identical(replay$snapshot$directory, first$snapshot$directory),
            identical(replay$stages$rules[[reference]]$order, first$stages$rules[[reference]]$order),
            identical(rerun_exposure_points(replay, reference), first_points))

  prior_marker <- tools::md5sum(first_marker)
  call_rerun_cli(c(base, "--pilot", ids[2L]))
  pilot_dir <- new_rerun_directory(reports, cohort)
  pilot <- read_rerun_report(pilot_dir, reference)
  pilot_text <- readLines(file.path(pilot_dir, "REPORT.md"), warn = FALSE)
  stopifnot(identical(tools::md5sum(first_marker), prior_marker), identical(readLines(current), first$snapshot$directory),
            is.null(pilot$example$met_session), any(grepl("example.*unavailable|unavailable.*example", pilot_text,
              ignore.case = TRUE)), identical(rerun_exposure_points(pilot, reference)$session, ids[2L]))
  reports <- c(reports, pilot_dir)

  call_rerun_cli(c(base, "--refresh"))
  second_dir <- new_rerun_directory(reports, cohort)
  second <- read_rerun_report(second_dir, reference)
  second_points <- rerun_exposure_points(second, reference)
  stopifnot(!identical(first$snapshot$directory, second$snapshot$directory),
            identical(readLines(current), second$snapshot$directory), setequal(second_points$session, ids),
            all(second_points$session_order[match(ids[1:2], second_points$session)] ==
                  1L + first_points$session_order[match(ids[1:2], first_points$session)]),
            all(second_points$session_order[match(ids[3:5], second_points$session)] ==
                  first_points$session_order[match(ids[3:5], first_points$session)]))
  reports <- c(reports, second_dir)

  # Raw and augmented files, plus the derivatives beside them, are inaccessible
  # under their recorded paths. The archived report must use its saved inputs.
  mice <- file.path(root, c("ZA882", "ZB883", "ZC884"))
  hidden <- paste0(mice, ".hidden")
  stopifnot(all(file.rename(mice, hidden)))
  prior_latest <- rerun_file_hashes(cohort)
  prior_report <- tools::md5sum(list.files(first_dir, full.names = TRUE, pattern = "[.]png$|^REPORT[.]md$"))
  call_rerun_cli(c("--render-only", first_dir))
  archived_dir <- new_rerun_directory(reports, cohort)
  archived <- read_rerun_report(archived_dir, reference)
  stopifnot(identical(archived$snapshot$directory, first$snapshot$directory),
            identical(rerun_exposure_points(archived, reference), first_points),
            identical(tools::md5sum(names(prior_report)), prior_report),
            identical(readLines(current), second$snapshot$directory),
            file.path(archived_dir, "REPORT.md") %in% resolve_rerun_links(rerun_md_links(first_marker), first_marker),
            identical(tools::md5sum(setdiff(names(prior_latest), first_marker)), prior_latest[setdiff(names(prior_latest), first_marker)]))

  order <- file.path(first$stages$rules[[reference]]$order, "session_order_summary.rds")
  stopifnot(file.rename(order, paste0(order, ".inaccessible")))
  prior_latest <- rerun_file_hashes(cohort)
  call_rerun_cli(c("--render-only", first_dir), failure = "session_order_summary|checksum|SHA-256")
  stopifnot(identical(rerun_file_hashes(cohort), prior_latest), identical(readLines(current), second$snapshot$directory))
  invisible(NULL)
}

if (sys.nframe() == 0L) test_context_switch_rerun_cli()
