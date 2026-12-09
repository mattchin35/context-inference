# In-memory fold assignment for prediction within known TTS sessions.

# Assign each eligible block to a balanced test fold within its own session.
#
# Args:
#   blocks: data.frame(n_blocks, p) of prepared eligible rows with character
#     mouse/session/row_id, numeric original session-local block_ix, nonnegative
#     numeric tts (choices) and nrew (previous rewarded trials), and side
#     (right or left, character or factor). Row and block identities are unique.
#   sessions: data.frame(n_sessions, p) with character mouse/session. Session
#     IDs are globally unique and the roster includes sessions with zero blocks.
#   requested_k: positive integer-valued scalar (number of test folds).
#   seed: nonnegative integer-valued scalar for this assignment's RNG scope.
#
# Returns:
#   Named list with integer requested_k, integer used_k, logical feasible,
#   manifest (row_id, mouse, session, block_ix, integer fold), support (mouse,
#   session, n_eligible, logical limiting), and training_support (fold, mouse,
#   session, side, n_blocks, n_distinct_nrew). A session is limiting if its count
#   equals the minimum and forces a reduction. If used_k < 2, the manifest and
#   training_support have zero rows. Fold and support counts are unitless.
assign_tts_cv_folds <- function(blocks, sessions, requested_k, seed) {
  if (!is.numeric(requested_k) || length(requested_k) != 1L || !is.finite(requested_k) ||
      requested_k < 1 || requested_k > .Machine$integer.max || requested_k != floor(requested_k)) {
    stop("requested_k must be a positive integer scalar.", call. = FALSE)
  }
  if (!is.numeric(seed) || length(seed) != 1L || !is.finite(seed) ||
      seed < 0 || seed > .Machine$integer.max || seed != floor(seed)) {
    stop("seed must be a nonnegative integer scalar.", call. = FALSE)
  }
  validate_tts_cv_roster(sessions)
  validate_tts_cv_block_keys(blocks, sessions, "blocks")
  validate_tts_cv_model_inputs(blocks)

  support <- sessions[order(sessions$session, method = "radix"), c("mouse", "session"), drop = FALSE]
  rownames(support) <- NULL
  support$n_eligible <- tabulate(match(blocks$session, support$session), nbins = nrow(support))
  requested_k <- as.integer(requested_k)
  used_k <- if (nrow(support)) min(requested_k, min(support$n_eligible)) else 0L
  support$limiting <- support$n_eligible == used_k & used_k < requested_k
  feasible <- used_k >= 2L

  # Sort by the original numeric indices so CSV row order cannot change the map.
  block_order <- if (feasible) order(blocks$session, blocks$block_ix, method = "radix") else integer()
  blocks <- blocks[block_order, , drop = FALSE]
  fold_count <- if (feasible) used_k else 0L
  folds <- if (feasible) draw_tts_cv_folds(support$n_eligible, fold_count, seed) else integer()
  manifest <- blocks[, c("row_id", "mouse", "session", "block_ix"), drop = FALSE]
  rownames(manifest) <- NULL
  manifest$fold <- folds
  training_support <- summarize_tts_cv_training_support(blocks, folds, support, fold_count)
  list(manifest = manifest, requested_k = requested_k, used_k = used_k,
       feasible = feasible, support = support, training_support = training_support)
}

# Check the owned roster before using it to validate block rows or count support.
# Args: sessions data.frame(n_sessions, p) with character mouse/session IDs.
# Returns: invisible NULL or an error. IDs have no physical units.
validate_tts_cv_roster <- function(sessions) {
  validate_tts_cv_columns(sessions, c("mouse", "session"), "session roster")
  validate_tts_cv_ids(sessions$mouse, "session roster mouse")
  validate_tts_cv_ids(sessions$session, "session roster session")
  if (anyDuplicated(sessions$session)) {
    stop("Each session must have a unique row and owner in the session roster.", call. = FALSE)
  }
  invisible(NULL)
}

# Check one block per original mouse/session/index and the declared session owner.
# Args: rows data.frame(n_blocks, p) with character mouse/session/row_id and
#   numeric original block_ix. sessions is a validated session roster data.frame.
#   label is a character scalar describing the source table. Indices are unitless.
# Returns: invisible NULL or an error.
validate_tts_cv_block_keys <- function(rows, sessions, label) {
  key_columns <- c("mouse", "session", "block_ix")
  validate_tts_cv_columns(rows, c(key_columns, "row_id"), label)
  validate_tts_cv_ids(rows$mouse, paste(label, "mouse"))
  validate_tts_cv_ids(rows$session, paste(label, "session"))
  validate_tts_cv_ids(rows$row_id, paste(label, "row_id"))
  block_ix <- rows$block_ix
  if (!is.numeric(block_ix) || any(!is.finite(block_ix) | block_ix < 0 | block_ix != floor(block_ix))) {
    stop(label, " contains an invalid original block_ix.", call. = FALSE)
  }
  if (anyDuplicated(rows$row_id) || anyDuplicated(rows[, key_columns, drop = FALSE])) {
    stop(label, " contains duplicate row_id or original block keys.", call. = FALSE)
  }
  roster_row <- match(rows$session, sessions$session)
  if (anyNA(roster_row) || any(rows$mouse != sessions$mouse[roster_row])) {
    stop(label, " session IDs and mouse owners must agree with the session roster.", call. = FALSE)
  }
  invisible(NULL)
}

# Check that frozen modeling inputs are eligible without filtering or recoding.
# Args: blocks data.frame(n_blocks, p) with tts (choices), nrew (previous rewarded
#   trials) and right/left side (character or factor).
# Returns: invisible NULL or an error for missing or invalid values.
validate_tts_cv_model_inputs <- function(blocks) {
  validate_tts_cv_columns(blocks, c("tts", "nrew", "side"), "blocks")
  if (!is.numeric(blocks$tts) || any(!is.finite(blocks$tts) | blocks$tts < 0) ||
      !is.numeric(blocks$nrew) || any(!is.finite(blocks$nrew) | blocks$nrew < 0)) {
    stop("blocks must have finite, nonnegative tts and nrew values.", call. = FALSE)
  }
  if (!all(blocks$side %in% c("right", "left"))) {
    stop("blocks must have a right or left side on every row.", call. = FALSE)
  }
  invisible(NULL)
}

# Check a table schema. Args: rows data.frame(n_rows, p), required character
#   vector of column names, and label character scalar. No physical units.
# Returns: invisible NULL or an error listing missing required columns.
validate_tts_cv_columns <- function(rows, required, label) {
  if (!is.data.frame(rows)) stop(label, " must be a data.frame.", call. = FALSE)
  missing_columns <- setdiff(required, names(rows))
  if (length(missing_columns)) {
    stop(label, " is missing required columns: ", paste(missing_columns, collapse = ", "), call. = FALSE)
  }
  invisible(NULL)
}

# Check an identity column. Args: ids character(n_rows), label character(1).
# Returns: invisible NULL or an error for a missing or blank ID. No units.
validate_tts_cv_ids <- function(ids, label) {
  if (!is.character(ids) || anyNA(ids) || any(!nzchar(trimws(ids)))) {
    stop(label, " IDs must be nonmissing, nonblank character values.", call. = FALSE)
  }
  invisible(NULL)
}

# Draw balanced fold labels without changing the caller's random sequence.
# Args: session_counts integer(n_sessions) of eligible rows in sorted session
#   order, used_k integer(1) >= 2 and <= every session count, seed integer-valued
#   scalar. All counts are unitless. Returns integer(sum(session_counts)).
draw_tts_cv_folds <- function(session_counts, used_k, seed) {
  had_rng <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  if (had_rng) previous_rng <- get(".Random.seed", envir = .GlobalEnv)
  on.exit({
    if (had_rng) assign(".Random.seed", previous_rng, envir = .GlobalEnv)
    else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
      rm(".Random.seed", envir = .GlobalEnv)
    }
  })
  set.seed(seed)
  folds <- integer(sum(session_counts))
  offsets <- c(0L, cumsum(session_counts))
  for (index in seq_along(session_counts)) {
    rows <- seq.int(offsets[index] + 1L, offsets[index + 1L])
    # Choose which folds get the extra rows before shuffling blocks between folds.
    labels <- rep(sample.int(used_k), length.out = length(rows))
    folds[rows] <- labels[sample.int(length(rows))]
  }
  folds
}

# Count training blocks and distinct previous reward counts by fold/session/side.
# Args: blocks data.frame(n_blocks, p) with session, side and nrew (rewarded
#   trials), folds integer(n_blocks) of test labels aligned to blocks, sessions
#   data.frame(n_sessions, p) with character mouse/session, and fold_count
#   integer(1). For an infeasible assignment, all block and fold inputs are empty.
# Returns: data.frame(fold_count * n_sessions * 2, 6), with both sides even when
#   absent. n_blocks and n_distinct_nrew are unitless counts of training support.
summarize_tts_cv_training_support <- function(blocks, folds, sessions, fold_count) {
  sides <- c("right", "left")
  support <- expand.grid(side = sides, session = sessions$session, fold = seq_len(fold_count),
                         KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  support$mouse <- sessions$mouse[match(support$session, sessions$session)]
  support$n_blocks <- integer(nrow(support))
  support$n_distinct_nrew <- integer(nrow(support))
  for (fold in seq_len(fold_count)) {
    in_train <- folds != fold
    training <- data.frame(side = factor(blocks$side[in_train], levels = sides),
                           session = factor(blocks$session[in_train], levels = sessions$session),
                           nrew = blocks$nrew[in_train])
    distinct <- unique(training)
    # table() uses the same side-within-session ordering as the support grid.
    fold_rows <- support$fold == fold
    support$n_blocks[fold_rows] <- as.integer(table(training$side, training$session))
    support$n_distinct_nrew[fold_rows] <- as.integer(table(distinct$side, distinct$session))
  }
  support[, c("fold", "mouse", "session", "side", "n_blocks", "n_distinct_nrew"), drop = FALSE]
}
