# Assign original blocks and recover choice counts for held-out comparisons.

.heldout_block_file <- NULL
.heldout_block_frame <- NULL
for (.heldout_block_frame in rev(sys.frames())) {
  if (!is.null(.heldout_block_frame$ofile)) {
    .heldout_block_file <- .heldout_block_frame$ofile
    break
  }
}
source(file.path(dirname(normalizePath(.heldout_block_file, mustWork = TRUE)), "tts_cv.R"), local = TRUE)
rm(.heldout_block_file, .heldout_block_frame)

# Input: frozen audit data.frame, one row per original block in a single
# session, with character mouse/session/row_id, integer-valued block_ix and
# the original logical eligibility markers and exclusion reasons.
# Returns: data.frame of 16 assignments per original block, including its
# sorted position, predecessor, portion and fit eligibility. Indices are
# unitless. Fit eligibility only selects rows; original reward lags stay intact.
assign_heldout_blocks <- function(audit) {
  audit <- ordered_heldout_audit(audit)
  positions <- seq_len(nrow(audit))
  assignment <- audit
  assignment$block_position <- positions
  assignment$predecessor_row_id <- c(NA_character_, head(audit$row_id, -1L))
  assignment$predecessor_block_ix <- c(NA_integer_, head(audit$block_ix, -1L))

  designs <- c(five_fold = 5L, ten_fold = 10L, chronological = 1L)
  splits <- list()
  for (design in names(designs)) {
    n_folds <- designs[[design]]
    ends <- floor((0:n_folds) * nrow(audit) / n_folds)
    if (design == "chronological") ends[1L] <- floor(nrow(audit) / 2)
    for (fold in seq_len(n_folds)) {
      heldout <- positions > ends[fold] & positions <= ends[fold + 1L]
      predecessor_heldout <- !heldout & c(FALSE, head(heldout, -1L))
      split <- assignment
      split$design <- design
      split$fold <- fold
      split$portion <- ifelse(heldout, "heldout", "shared")
      split$predecessor_heldout <- predecessor_heldout
      split$fit_eligible <- audit$included & !heldout & !predecessor_heldout
      split$fit_exclusion_reason <- add_tts_exclusion_reason(audit$exclusion_reason, heldout, "heldout")
      split$fit_exclusion_reason <- add_tts_exclusion_reason(
        split$fit_exclusion_reason, predecessor_heldout, "heldout_predecessor")
      splits[[length(splits) + 1L]] <- split
    }
  }
  result <- do.call(rbind, splits)
  rownames(result) <- NULL
  result
}

# Inputs: one session's original audit and its frozen eligible TTS data.frame
# (tts in choices, nrew in previous rewarded trials, side right/left). The two
# detail data.frames contain the producer's trial columns plus mouse/session.
# With allow_missing, NULL denotes missing detail. Optional block_mapping is a
# verified data.frame with mouse, session, block_ix, trial_cur_block and
# correct_side, one row per original block (IDs unitless).
# allow_extra_terminal permits one documented extra terminal block with no
# included choices. It is recorded as evidence without assigning it to a split.
# Returns: list(choices, block_evidence). choices has one row per included
# block/outcome/position in the requested windows, directional stratum and
# logical success. block_evidence preserves original keys, exclusions, context
# and both outcomes' coverage for each original block and any verified extra.
# Partial runs also return named unavailable reasons, empty for verified outcomes.
prepare_block_choices <- function(audit, blocks, persistence, accuracy, allow_extra_terminal = FALSE,
                                  block_mapping = NULL, allow_missing = FALSE) {
  audit <- ordered_heldout_audit(audit)
  if (!is.logical(allow_extra_terminal) || length(allow_extra_terminal) != 1L ||
      is.na(allow_extra_terminal)) stop("allow_extra_terminal must be one logical value.", call. = FALSE)
  owner <- audit[1L, c("mouse", "session")]
  validate_tts_cv_block_keys(blocks, owner, "frozen TTS blocks")
  validate_tts_cv_model_inputs(blocks)
  tts_rows <- match(blocks$row_id, audit$row_id)
  if (!setequal(blocks$row_id, audit$row_id[audit$included]) ||
      any(blocks$block_ix != audit$block_ix[tts_rows])) {
    stop("Frozen TTS blocks do not match the eligible audit keys.", call. = FALSE)
  }

  reasons <- c(switch_persistence = "", post_first_correct_accuracy = "")
  if (is.null(accuracy) && allow_missing) {
    reasons["post_first_correct_accuracy"] <- "Missing accuracy trial detail."
  } else {
    accuracy <- validate_heldout_detail(accuracy, "post_first_correct_accuracy", owner)
  }
  persistence_input <- persistence
  if (is.null(persistence) && allow_missing) {
    reasons["switch_persistence"] <- "Missing persistence trial detail."
  } else {
    persistence <- validate_heldout_detail(persistence, "switch_persistence", owner)
  }

  mapping <- if (is.null(accuracy) && !is.null(persistence)) {
    verified_heldout_mapping(block_mapping, audit, blocks, owner)
  }
  detail_ix <- if (is.null(accuracy)) audit$block_ix else sort(accuracy$blocks$block_ix)
  extra <- setdiff(detail_ix, audit$block_ix)
  if (!all(audit$block_ix %in% detail_ix) ||
      (length(extra) && !(allow_extra_terminal && length(extra) == 1L && extra > max(audit$block_ix)))) {
    stop("Accuracy detail block coverage differs from the frozen audit.", call. = FALSE)
  }
  empty_meta <- data.frame(included = NA, exclusion_reason = NA_character_, n_trials = NA_integer_,
                           n_choices = NA_integer_, last_position = NA_integer_)[rep(1L, length(detail_ix)), ]
  accuracy_meta <- if (is.null(accuracy)) empty_meta else accuracy$blocks[match(detail_ix, accuracy$blocks$block_ix), ]
  sides <- if (!is.null(accuracy)) as.character(accuracy_meta$correct_side) else
    if (!is.null(mapping)) mapping$correct_side else rep(NA_character_, length(detail_ix))
  previous_sides <- c(NA_character_, head(sides, -1L))
  changes <- c(FALSE, tail(sides, -1L) != head(sides, -1L))
  direction <- rep(NA_character_, length(detail_ix))
  changed_rows <- which(changes)
  direction[changed_rows] <- ifelse(sides[changed_rows] == "right", "L_to_R", "R_to_L")
  persistence_meta <- empty_meta
  if (!is.null(persistence)) {
    covered <- setequal(persistence$blocks$block_ix, detail_ix[changed_rows])
    candidate <- persistence$blocks[match(detail_ix, persistence$blocks$block_ix), ]
    aligned <- covered && all(candidate$previous_context_side[changed_rows] == previous_sides[changed_rows] &
      candidate$current_context_side[changed_rows] == sides[changed_rows] &
      candidate$switch_direction[changed_rows] == direction[changed_rows])
    if (!is.null(accuracy)) {
      if (!covered) stop("Persistence detail must cover exactly the original context changes.", call. = FALSE)
      if (!aligned) stop("Persistence context sides or directions disagree with accuracy detail.", call. = FALSE)
    } else if (is.null(mapping) || !aligned || !heldout_detail_matches_mapping(persistence_input, mapping)) {
      persistence <- NULL
      reasons["switch_persistence"] <- "Missing accuracy detail and no verified independent block mapping for persistence."
    }
    if (!is.null(persistence)) {
      persistence_meta <- candidate
      persistence_meta$n_trials[!changes] <- 0L
      persistence_meta$n_choices[!changes] <- 0L
    }
  }
  if (!is.null(accuracy) && any(as.character(blocks$side) != sides[match(blocks$block_ix, detail_ix)])) {
    stop("Frozen TTS sides disagree with accuracy detail.", call. = FALSE)
  }

  empty_choices <- data.frame(block_ix = integer(), outcome = character(), stratum = character(),
                              position = integer(), success = logical())
  choice_rows <- rbind(empty_choices, persistence$choices, accuracy$choices)
  if (any(choice_rows$block_ix %in% extra)) stop("The extra terminal block contributes choices.", call. = FALSE)
  evidence <- audit[match(detail_ix, audit$block_ix), ]
  evidence$mouse <- owner$mouse
  evidence$session <- owner$session
  evidence$block_ix <- detail_ix
  evidence$block_position <- seq_along(detail_ix)
  evidence$predecessor_row_id <- c(NA_character_, head(evidence$row_id, -1L))
  evidence$predecessor_block_ix <- c(NA_integer_, head(detail_ix, -1L))
  evidence$is_last_block <- evidence$block_position == nrow(audit)
  evidence$in_frozen_audit <- !is.na(evidence$row_id)
  evidence$previous_context_side <- previous_sides
  evidence$current_context_side <- sides
  evidence$context_changed <- changes
  evidence$switch_direction <- direction
  for (field in c("included", "exclusion_reason", "n_trials", "n_choices", "last_position")) {
    evidence[[paste0("accuracy_", field)]] <- accuracy_meta[[field]]
    evidence[[paste0("persistence_", field)]] <- persistence_meta[[field]]
  }
  choices <- choice_rows[choice_rows$position <= 4L, ]
  choices <- choices[order(choices$block_ix, choices$outcome, choices$position), ]
  choices$row_id <- audit$row_id[match(choices$block_ix, audit$block_ix)]
  choices$mouse <- rep(owner$mouse, nrow(choices))
  choices$session <- rep(owner$session, nrow(choices))
  rownames(evidence) <- rownames(choices) <- NULL
  result <- list(choices = choices[c("mouse", "session", "block_ix", "row_id", "outcome", "stratum",
                                     "position", "success")], block_evidence = evidence)
  if (allow_missing) result$unavailable_reasons <- reasons
  result
}

# Inputs: independent block crosswalk, frozen audit and eligible TTS rows,
# and one session owner. Returns the verified crosswalk in audit order, or
# NULL if owner, original/raw IDs or correct sides cannot be established.
verified_heldout_mapping <- function(mapping, audit, blocks, owner) {
  fields <- c("mouse", "session", "block_ix", "trial_cur_block", "correct_side")
  if (!is.data.frame(mapping) || !all(fields %in% names(mapping)) ||
      !all(mapping$mouse %in% owner$mouse & mapping$session %in% owner$session) ||
      anyDuplicated(mapping$block_ix) || !setequal(mapping$block_ix, audit$block_ix) ||
      !is.numeric(mapping$trial_cur_block) || anyDuplicated(mapping$trial_cur_block) ||
      !all(is.finite(mapping$trial_cur_block) & mapping$trial_cur_block >= 0 &
           mapping$trial_cur_block == floor(mapping$trial_cur_block)) ||
      !all(mapping$correct_side %in% c("left", "right"))) return(NULL)
  mapping <- mapping[match(audit$block_ix, mapping$block_ix), ]
  expected <- mapping$correct_side[match(blocks$block_ix, mapping$block_ix)]
  if (any(diff(mapping$trial_cur_block) <= 0) || any(as.character(blocks$side) != expected)) return(NULL)
  mapping
}

# Inputs: producer persistence rows and a verified independent crosswalk.
# Returns whether every trial row has the independently verified raw block ID.
heldout_detail_matches_mapping <- function(detail, mapping) {
  raw <- suppressWarnings(as.numeric(as.character(detail$trial_cur_block)))
  expected <- mapping$trial_cur_block[match(detail$block_ix, mapping$block_ix)]
  length(raw) == nrow(detail) && !anyNA(raw) && !anyNA(expected) && all(raw == expected)
}

# Inputs: assignments from assign_heldout_blocks(), prepared from
# prepare_block_choices(), and one 27-row whole-session count table.
# Returns: 27 integer-valued cells per split portion with mouse, session,
# design, fold, portion, outcome, stratum, position, successes and blocks.
# All positions and counts are unitless. In partial runs, unavailable outcomes
# have NA counts and a reason. Missing reference keys are errors.
count_split_choices <- function(assignments, prepared, reference_counts) {
  evidence <- prepared$block_evidence
  audit <- evidence[evidence$in_frozen_audit, ]
  expected <- assign_heldout_blocks(audit)
  split_keys <- c("mouse", "session", "block_ix", "row_id", "design", "fold", "portion")
  validate_tts_cv_columns(assignments, split_keys, "held-out assignments")
  assignment_key <- do.call(paste, c(assignments[split_keys], sep = "\r"))
  expected_key <- do.call(paste, c(expected[split_keys], sep = "\r"))
  if (anyDuplicated(assignment_key) || !setequal(assignment_key, expected_key)) {
    stop("Held-out assignments must partition every original block in every split.", call. = FALSE)
  }
  owner <- audit[1L, c("mouse", "session")]
  grid <- heldout_count_grid()
  cells <- c("outcome", "stratum", "position")
  cell_keys <- do.call(paste, c(grid[cells], sep = "\r"))
  validate_tts_cv_columns(reference_counts, c(names(owner), cells, "successes", "blocks"),
                         "whole-session reference")
  reference_keys <- do.call(paste, c(reference_counts[cells], sep = "\r"))
  if (nrow(reference_counts) != nrow(grid) || anyDuplicated(reference_keys) ||
      !setequal(reference_keys, cell_keys) ||
      !all(reference_counts$mouse %in% owner$mouse & reference_counts$session %in% owner$session)) {
    stop("Whole-session reference must cover the 27 cells for this session.", call. = FALSE)
  }
  reference <- reference_counts[match(cell_keys, reference_keys), ]
  reasons <- prepared$unavailable_reasons
  cell_reasons <- if (is.null(reasons)) rep("", nrow(grid)) else unname(reasons[grid$outcome])
  verified <- cell_reasons == ""

  choices <- prepared$choices
  validate_tts_cv_columns(choices, c(names(owner), "row_id", "block_ix", cells, "success"), "prepared choices")
  choice_rows <- match(choices$row_id, audit$row_id)
  if (anyNA(choice_rows) || anyNA(choices$block_ix) ||
      anyDuplicated(choices[c("row_id", "outcome", "position")]) ||
      !is.logical(choices$success) || anyNA(choices$success) ||
      !all(choices$mouse %in% owner$mouse & choices$session %in% owner$session) ||
      !all(choices$block_ix == audit$block_ix[choice_rows])) {
    stop("Prepared choices have invalid or duplicate block and choice keys.", call. = FALSE)
  }
  directional <- match(do.call(paste, c(choices[cells], sep = "\r")), cell_keys)
  combined_choices <- choices[cells]
  combined_choices$stratum <- rep("combined", nrow(choices))
  combined <- match(do.call(paste, c(combined_choices, sep = "\r")), cell_keys)
  if (anyNA(directional) || any(choices$stratum == "combined")) {
    stop("Prepared choices require valid directional strata and positions.", call. = FALSE)
  }
  cell <- c(directional, combined)
  successes <- rep(choices$success, 2L)
  n_cells <- nrow(grid)
  total_successes <- tabulate(cell[successes], n_cells)
  total_blocks <- tabulate(cell, n_cells)
  if (!is.numeric(reference$successes) || !is.numeric(reference$blocks) ||
      !all(is.finite(reference$successes[verified]) & is.finite(reference$blocks[verified])) ||
      any(total_successes[verified] != reference$successes[verified] | total_blocks[verified] != reference$blocks[verified])) {
    stop("Reconstructed whole-session counts disagree with the reference.", call. = FALSE)
  }

  splits <- unique(expected[c("design", "fold")])
  portions <- rep(c("shared", "heldout"), each = n_cells)
  results <- lapply(seq_len(nrow(splits)), function(index) {
    design <- splits$design[index]
    fold <- splits$fold[index]
    split <- expected[expected$design == design & expected$fold == fold, ]
    heldout <- split$portion[match(choices$row_id, split$row_id)] == "heldout"
    portion_cell <- cell + n_cells * rep(heldout, 2L)
    blocks <- tabulate(portion_cell, 2L * n_cells)
    n_successes <- tabulate(portion_cell[successes], 2L * n_cells)
    if (any(blocks[seq_len(n_cells)] + tail(blocks, n_cells) != total_blocks |
            n_successes[seq_len(n_cells)] + tail(n_successes, n_cells) != total_successes)) {
      stop("Shared and held-out counts must reconcile to whole-session counts.", call. = FALSE)
    }
    available <- rep(verified, 2L)
    result <- data.frame(mouse = owner$mouse, session = owner$session, design = design, fold = fold,
                         portion = portions, rbind(grid, grid), successes = n_successes, blocks = blocks)
    result$successes[!available] <- result$blocks[!available] <- NA_integer_
    if (!is.null(reasons)) result$unavailable_reason <- rep(cell_reasons, 2L)
    result
  })
  do.call(rbind, results)
}

# Input: one-session audit as in assign_heldout_blocks(). Returns the same
# data.frame sorted by original block_ix, or rejects ambiguous identity/eligibility.
ordered_heldout_audit <- function(audit) {
  validate_tts_cv_columns(audit, c("mouse", "session", "included", "is_first_block", "exclusion_reason"),
                         "frozen audit")
  owner <- unique(audit[c("mouse", "session")])
  if (nrow(owner) != 1L) stop("Held-out assignment requires the audit of exactly one session.", call. = FALSE)
  validate_tts_cv_block_keys(audit, owner, "frozen audit")
  audit <- audit[order(audit$block_ix), ]
  if (!is.logical(audit$included) || anyNA(audit$included) ||
      !identical(audit$is_first_block, seq_len(nrow(audit)) == 1L) || audit$included[1L] ||
      !is.character(audit$exclusion_reason) || anyNA(audit$exclusion_reason) ||
      !all(audit$included == (audit$exclusion_reason == ""))) {
    stop("Frozen audit has inconsistent first-block or eligibility markers.", call. = FALSE)
  }
  audit
}

# Inputs: one outcome's loaded trial data.frame, outcome string and a one-row
# mouse/session owner. Returns per-block contexts/flags and all included
# choices with unitless integer positions and logical outcomes.
validate_heldout_detail <- function(detail, outcome, owner) {
  persistence <- outcome == "switch_persistence"
  side <- if (persistence) "switch_direction" else "correct_side"
  contexts <- if (persistence) c("previous_context_side", "current_context_side")
  position_column <- if (persistence) "choice_trial_after_switch" else "choice_trial_after_first_correct"
  success_column <- if (persistence) "stay" else "correct"
  first_position <- if (persistence) 1L else 0L
  valid_strata <- if (persistence) c("L_to_R", "R_to_L") else c("left", "right")
  block_flag <- "include_block_in_session_metric"
  trial_flag <- "include_trial_in_session_metric"
  validate_tts_cv_columns(detail, c("mouse", "session", "block_ix", side, contexts,
                                    block_flag, trial_flag, "exclusion_reason",
                                    position_column, success_column), outcome)
  if (!all(detail$mouse %in% owner$mouse & detail$session %in% owner$session) ||
      !is.numeric(detail$block_ix) ||
      !all(is.finite(detail$block_ix) & detail$block_ix >= 0 & floor(detail$block_ix) == detail$block_ix) ||
      !all(detail[[side]] %in% valid_strata) ||
      !all(vapply(detail[contexts], function(values) all(values %in% c("left", "right")), logical(1)))) {
    stop(outcome, " has invalid block keys, ownership or context sides.", call. = FALSE)
  }
  detail$included <- parse_heldout_boolean(detail[[block_flag]], block_flag, outcome)
  include <- parse_heldout_boolean(detail[[trial_flag]], trial_flag, outcome)
  if (any(include & !detail$included)) {
    stop(outcome, " includes a trial from an excluded block.", call. = FALSE)
  }
  detail$exclusion_reason <- as.character(detail$exclusion_reason)
  detail$exclusion_reason[is.na(detail$exclusion_reason) | detail$exclusion_reason == "None"] <- ""
  blocks <- unique(detail[c("block_ix", side, contexts, "included", "exclusion_reason")])
  if (anyDuplicated(blocks$block_ix)) {
    stop(outcome, " has inconsistent block sides, inclusion or exclusion reasons.", call. = FALSE)
  }
  position <- suppressWarnings(as.numeric(as.character(detail[[position_column]][include])))
  success <- parse_heldout_boolean(detail[[success_column]][include], success_column, outcome)
  choices <- data.frame(block_ix = detail$block_ix[include], outcome = rep(outcome, sum(include)),
                        stratum = as.character(detail[[side]][include]), position = position, success = success)
  if (!all(is.finite(position) & position == floor(position) &
           position >= first_position & position <= .Machine$integer.max) ||
      anyDuplicated(choices[c("block_ix", "position")])) {
    stop(outcome, " has invalid or duplicate included choice positions.", call. = FALSE)
  }
  choices$position <- as.integer(choices$position)
  ordered <- order(choices$block_ix, choices$position)
  choice_groups <- split(ordered, choices$block_ix[ordered])
  for (rows in choice_groups) {
    values <- choices$success[rows]
    expected <- seq.int(from = first_position, length.out = length(rows))
    valid <- if (persistence) all(head(values, -1L)) && !tail(values, 1L) else values[1L]
    if (!identical(choices$position[rows], expected) || !valid) {
      stop(outcome, " has an invalid switch or first-correct sequence.", call. = FALSE)
    }
  }
  blocks$n_trials <- tabulate(match(detail$block_ix, blocks$block_ix), nrow(blocks))
  blocks$n_choices <- tabulate(match(choices$block_ix, blocks$block_ix), nrow(blocks))
  if (any(blocks$included != (blocks$n_choices > 0L) |
          blocks$included != (blocks$exclusion_reason == ""))) {
    stop(outcome, " block flags disagree with choice support or exclusion reasons.", call. = FALSE)
  }
  last_rows <- match(blocks$block_ix, rev(choices$block_ix[ordered]))
  blocks$last_position <- rev(choices$position[ordered])[last_rows]
  list(blocks = blocks, choices = choices)
}

# Inputs: boolean-like vector and character column/outcome names. Returns
# logical values of the same length, or rejects any missing/unrecognized flag.
parse_heldout_boolean <- function(values, column, outcome) {
  true <- c("true", "1", "1.0")
  false <- c("false", "0", "0.0")
  text <- tolower(trimws(as.character(values)))
  if (!all(text %in% c(true, false))) {
    stop(outcome, " has an invalid ", column, " flag.", call. = FALSE)
  }
  text %in% true
}

# Returns: the 27 canonical outcome/stratum/position cells. Positions are
# unitless and begin at 1 for persistence and 0 for first-correct accuracy.
heldout_count_grid <- function() {
  persistence <- expand.grid(position = 1:4, stratum = c("combined", "L_to_R", "R_to_L"),
                             KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  accuracy <- expand.grid(position = 0:4, stratum = c("combined", "left", "right"),
                          KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  rbind(transform(persistence, outcome = "switch_persistence"),
        transform(accuracy, outcome = "post_first_correct_accuracy"))[c("outcome", "stratum", "position")]
}
