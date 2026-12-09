# Prepare block-level inputs for the SAC trials-to-switch analyses.

# Load the existing cleaners and side decoder relative to this sourced file.
for (.tts_source_frame in rev(sys.frames())) {
  if (!is.null(.tts_source_frame$ofile)) {
    .tts_source_directory <- dirname(normalizePath(.tts_source_frame$ofile, mustWork = TRUE))
    break
  }
}
source(file.path(.tts_source_directory, "source_utils.R"), local = TRUE)
source_rcode("preprocessing/block_preprocessing.R")
source_rcode("block_residual_modeling.R")
rm(.tts_source_frame, .tts_source_directory)

# Prepare aligned numeric blocks and an audit of every original input row.
#
# Args:
#   block_df: data.frame (n_blocks, n_columns), possibly multiple sessions.
#     Required fields: block_ix, block_type, trials_to_correct, prev_n_rewarded,
#     a mouse identifier (mouse/source_mouse), and session identifier
#     (session/source_session_id/session_id/session_ID, in priority order).
#     TTS is behavioral choices before the first correct choice, in trials;
#     rewards are rewarded trials in the preceding block. Immediate correctness
#     remains zero. Source history values are never recomputed after exclusions.
#     If source_block_ix exists, it supplies the original session-local index;
#     input_block_ix preserves the input block_ix, which may be concatenated.
#     An existing logical is_first_block marker is preserved on prepared inputs.
#   exclude_first_block: logical scalar. If TRUE, exclude each session's initial
#     block, determined before any filtering by its minimum original block index.
#
# Returns:
#   list(blocks, audit). blocks is a data.frame (n_eligible, n_output_columns),
#   preserving input row order/source columns and adding character mouse/session/
#   row_id, numeric block_ix/tts/nrew, factor side (right,left), and logical
#   is_first_block. Original physical units remain trials/rewarded trials.
#   audit has n_blocks rows in input order with identity columns, is_first_block,
#   included (logical), and exclusion_reason (character; empty when included).
#   Exclusion tokens: first_block, invalid_tts, invalid_nrew, unknown_side.
#   Malformed identity and duplicate keys are errors, not excluded observations.
prepare_tts_blocks <- function(block_df, exclude_first_block = TRUE) {
  if (!is.data.frame(block_df)) stop("block_df must be a data.frame.")
  if (!is.logical(exclude_first_block) || length(exclude_first_block) != 1L ||
      is.na(exclude_first_block)) stop("exclude_first_block must be one logical value.")
  required <- c("block_ix", "block_type", "trials_to_correct", "prev_n_rewarded")
  missing_columns <- setdiff(required, names(block_df))
  if (length(missing_columns)) stop("Missing block columns: ", paste(missing_columns, collapse = ", "))

  # Existing sentinel cleaning uses ifelse(), so decode factors before cleaning.
  for (column in names(block_df)) {
    if (is.factor(block_df[[column]])) block_df[[column]] <- as.character(block_df[[column]])
  }
  blocks <- clean_block_dataframe(block_df, drop_missing_tts = FALSE)
  blocks$mouse <- resolve_tts_identity(blocks, c("mouse", "source_mouse"), "mouse")
  blocks$session <- resolve_tts_identity(
    blocks, c("session", "source_session_id", "session_id"), "session", "session_ID"
  )
  session_owners <- unique(blocks[, c("mouse", "session"), drop = FALSE])
  if (anyDuplicated(session_owners$session)) stop("Conflicting mouse identifiers for one session.")

  if (!"input_block_ix" %in% names(blocks)) blocks$input_block_ix <- blocks$block_ix
  block_column <- if ("source_block_ix" %in% names(blocks)) "source_block_ix" else "block_ix"
  blocks$block_ix <- suppressWarnings(as.numeric(as.character(blocks[[block_column]])))
  if (any(!is.finite(blocks$block_ix) | blocks$block_ix < 0 |
          blocks$block_ix != floor(blocks$block_ix))) stop("Invalid original block index.")
  blocks$row_id <- paste(blocks$mouse, blocks$session, blocks$block_ix, sep = "::")
  if (anyDuplicated(blocks$row_id)) stop("Duplicate mouse/session/block keys.")

  if (!"is_first_block" %in% names(blocks)) {
    minimum_block <- ave(blocks$block_ix, blocks$mouse, blocks$session, FUN = min)
    blocks$is_first_block <- blocks$block_ix == minimum_block
  } else if (!is.logical(blocks$is_first_block) || anyNA(blocks$is_first_block)) {
    stop("is_first_block must contain nonmissing logical markers.")
  }
  blocks$tts <- blocks$trials_to_correct
  blocks$nrew <- blocks$prev_n_rewarded
  blocks$side <- derive_block_side(blocks$block_type)
  reasons <- rep("", nrow(blocks))
  reasons <- add_tts_exclusion_reason(reasons, exclude_first_block & blocks$is_first_block, "first_block")
  reasons <- add_tts_exclusion_reason(reasons, !is.finite(blocks$tts) | blocks$tts < 0, "invalid_tts")
  reasons <- add_tts_exclusion_reason(reasons, !is.finite(blocks$nrew) | blocks$nrew < 0, "invalid_nrew")
  reasons <- add_tts_exclusion_reason(reasons, is.na(blocks$side), "unknown_side")
  audit <- blocks[, c("mouse", "session", "block_ix", "row_id", "is_first_block"), drop = FALSE]
  audit$included <- reasons == ""
  audit$exclusion_reason <- reasons
  list(blocks = blocks[audit$included, , drop = FALSE], audit = audit)
}

# Resolve identity aliases while allowing the legacy date-only session_ID.
#
# Args:
#   block_df: data.frame (n_blocks, n_columns).
#   columns: character vector of equivalent full-identity aliases, in priority
#     order. Nonmissing overlapping values must agree.
#   label: character scalar used in error messages (mouse/session).
#   fallback_columns: character vector used only where full IDs are missing;
#     these may contain a legacy shorter identifier rather than the full ID.
# Returns:
#   character vector (n_blocks), no physical units. Missing IDs are an error.
resolve_tts_identity <- function(block_df, columns, label, fallback_columns = character()) {
  available <- columns[columns %in% names(block_df)]
  fallback <- fallback_columns[fallback_columns %in% names(block_df)]
  if (!length(c(available, fallback))) stop("Missing ", label, " identifier column.")
  resolved <- rep(NA_character_, nrow(block_df))
  for (column in c(available, fallback)) {
    values <- trimws(as.character(block_df[[column]]))
    cleaned <- convertNoneToNA(data.frame(value = values, stringsAsFactors = FALSE), "value")$value
    overlap <- !is.na(resolved) & !is.na(cleaned)
    if (column %in% available && any(resolved[overlap] != cleaned[overlap])) {
      stop("Conflicting ", label, " identity aliases: ", column, ".")
    }
    fill <- is.na(resolved) & !is.na(cleaned)
    resolved[fill] <- cleaned[fill]
  }
  if (anyNA(resolved)) stop("Missing ", label, " identifier in input rows.")
  resolved
}

# Append an exclusion token on selected rows without losing earlier reasons.
# Args: reasons character(n_blocks), excluded logical(n_blocks) without NA,
#   and reason character(1). No physical units.
# Returns: character(n_blocks); multiple reasons separated by semicolons.
add_tts_exclusion_reason <- function(reasons, excluded, reason) {
  reasons[excluded] <- ifelse(reasons[excluded] == "", reason,
                              paste(reasons[excluded], reason, sep = ";"))
  reasons
}
