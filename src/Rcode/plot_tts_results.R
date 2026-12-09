# Render saved SAC TTS results; source-safe and independent of fit-cache inputs.
.tts_plot_script <- NULL
for (.tts_plot_frame in rev(sys.frames())) {
  if (!is.null(.tts_plot_frame$ofile)) {
    .tts_plot_script <- .tts_plot_frame$ofile
    break
  }
}
if (is.null(.tts_plot_script)) {
  .tts_plot_script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
}
.tts_plot_directory <- dirname(normalizePath(.tts_plot_script, mustWork = TRUE))
source(file.path(.tts_plot_directory, "tts_results.R"), local = TRUE)
source(file.path(.tts_plot_directory, "tts_plotting.R"), local = TRUE)
rm(.tts_plot_script, .tts_plot_frame)

# Render requested groups from a completed saved result without refitting.
# Args: result_dir character(1); output_dir NULL (fresh timestamp subdirectory)
#   or a new path; figures character subset F1-F9; session_id NULL (first saved
#   session) or exact canonical ID; population_model character(1), default M2.
# Returns data.frame with figure_id,path,source_path,caption_path,status,message.
# PNG/CSV/caption artifacts use explicit absolute paths; unavailable groups are
# reported as skipped. Existing output directories are never overwritten.
plot_tts_results <- function(result_dir, output_dir = NULL, figures = paste0("F", 1:9),
                              session_id = NULL, population_model = "M2") {
  if (!requireNamespace("ggplot2", quietly = TRUE)) stop("ggplot2 is required for figure rendering.")
  if (!length(figures) || any(!figures %in% paste0("F", 1:9))) stop("figures must be F1-F9 identifiers.")
  result_dir <- tts_absolute_path(result_dir, must_exist = TRUE)
  result <- load_tts_results(result_dir)
  if (is.null(session_id)) session_id <- unique(result$audit$session)[1]
  if (is.na(session_id) || !session_id %in% result$audit$session) stop("Requested session is not in saved result.")
  if (is.null(output_dir)) output_dir <- tts_new_run_directory(result_dir, "figures")
  output_dir <- tts_absolute_path(output_dir)
  if (file.exists(output_dir)) stop("Output directory already exists; refusing to overwrite: ", output_dir)
  dir.create(output_dir, recursive = TRUE)
  rows <- list()
  for (figure in unique(figures)) {
    panels <- tryCatch(tts_figure_panels(result, figure, session_id, population_model), error = identity)
    if (inherits(panels, "error")) {
      rows[[length(rows) + 1L]] <- data.frame(figure_id = figure, path = NA_character_,
        source_path = NA_character_, caption_path = NA_character_, status = "skipped",
        message = conditionMessage(panels), stringsAsFactors = FALSE)
      next
    }
    for (panel in panels) {
      path <- file.path(output_dir, paste0(panel$id, ".png"))
      source_path <- file.path(output_dir, paste0(panel$id, "_source.csv"))
      caption_path <- file.path(output_dir, paste0(panel$id, "_caption.txt"))
      utils::write.csv(panel$data, source_path, row.names = FALSE)
      writeLines(panel$caption, caption_path)
      error <- tryCatch({
        if (panel$kind == "3d") render_tts_3d(panel$data, path, panel$caption) else {
          ggplot2::ggsave(path, plot = tts_light_plot(panel$plot, panel$caption),
                           width = 13, height = 9, units = "in", dpi = 170, bg = "white")
        }
        NULL
      }, error = identity)
      rows[[length(rows) + 1L]] <- data.frame(figure_id = panel$id, path = path,
        source_path = source_path, caption_path = caption_path,
        status = if (is.null(error)) "ok" else "error",
        message = if (is.null(error)) "" else conditionMessage(error), stringsAsFactors = FALSE)
    }
  }
  manifest <- do.call(rbind, rows)
  utils::write.csv(manifest, file.path(output_dir, "figure_manifest.csv"), row.names = FALSE)
  scripts <- file.path(.tts_plot_directory, c("tts_plotting.R", "plot_tts_results.R"))
  dir.create(file.path(output_dir, "scripts"))
  file.copy(scripts, file.path(output_dir, "scripts"), overwrite = FALSE)
  metadata <- list(generator = "plot_tts_results", result_dir = result_dir,
    input_checksum = tools::md5sum(file.path(result_dir, "result.rds")),
    source_checksums = tools::md5sum(scripts), figures = figures, session_id = session_id,
    population_model = population_model, theme = "opaque white; black axes/text",
    ggplot2_version = as.character(utils::packageVersion("ggplot2")), r_version = R.version.string,
    render_time = format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z", tz = "America/New_York"))
  saveRDS(metadata, file.path(output_dir, "render_metadata.rds"))
  manifest
}

# Small explicit CLI boundary; no execution when this script is sourced.
# Args: none; reads commandArgs(TRUE). Returns the figure manifest invisibly.
main_tts_plots <- function() {
  arguments <- commandArgs(TRUE)
  options <- list()
  allowed <- c("--result-dir", "--output-dir", "--figures", "--session-id", "--population-model")
  index <- 1L
  while (index <= length(arguments)) {
    option <- arguments[index]
    if (!option %in% allowed || index == length(arguments)) stop("Expected --option value plotting arguments.")
    name <- gsub("-", "_", substring(option, 3))
    options[[name]] <- arguments[index + 1L]
    index <- index + 2L
  }
  if (is.null(options$result_dir)) stop("Supply --result-dir PATH to saved computation results.")
  if (!is.null(options$figures)) options$figures <- strsplit(options$figures, ",", fixed = TRUE)[[1]]
  manifest <- do.call(plot_tts_results, options)
  print(manifest)
  invisible(manifest)
}

if (sys.nframe() == 0L) main_tts_plots()
