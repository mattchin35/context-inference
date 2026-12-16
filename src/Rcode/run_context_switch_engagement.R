# Session input reader for the context-switch engagement analysis.
.engagement_runner_file <- NULL
.engagement_runner_frame <- NULL
for (.engagement_runner_frame in rev(sys.frames())) {
  if (!is.null(.engagement_runner_frame$ofile)) {
    .engagement_runner_file <- .engagement_runner_frame$ofile
    break
  }
}
if (is.null(.engagement_runner_file)) {
  .engagement_runner_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  if (!file.exists(.engagement_runner_file)) {
    .engagement_runner_file <- gsub("~+~", " ", .engagement_runner_file, fixed = TRUE)
  }
}
.engagement_runner_dir <- dirname(normalizePath(.engagement_runner_file, mustWork = TRUE))
source(file.path(.engagement_runner_dir, "context_switch_engagement.R"), local = TRUE)
rm(.engagement_runner_file, .engagement_runner_frame)

# Args: owner, one roster row with character mouse/session/input_csv; audit,
# all of that owner's original block_ix values; blocks, eligible block_ix/side
# rows for the same owner. Block and trial identifiers are unitless integers.
# Returns: one data.frame of in-scope attempts in raw CSV order, with owner
# keys, cur_trial, frozen block_ix, verified correct_side, raw action/state,
# numeric correct/reward/manual flags and epoch seconds for both timestamps.
# Modern inputs also retain trial_outcome. The owner attribute supplies the
# session keys for an empty attempt table. Reports an error on ambiguous joins.
read_engagement_trials <- function(owner, audit, blocks) {
  session <- owner$session[[1L]]
  stem <- file.path(dirname(owner$input_csv[[1L]]), session)
  raw <- read_engagement_csv(paste0(stem, "_trials.csv"),
                             c("session_ID", "cur_trial", "cur_block", "state", "action",
                               "correct", "reward", "start_time", "choice_time"))
  detail <- read_engagement_csv(paste0(stem, "_post_first_correct_accuracy_trials.csv"),
                                c("cur_trial", "trial_cur_block", "block_ix", "correct_side"))
  wrong_session <- which(!raw$session_ID %in% session)
  if (length(wrong_session)) {
    stop(session, ": raw session ID disagrees at trial ", raw$cur_trial[wrong_session[1L]], call. = FALSE)
  }
  if ("session" %in% names(detail) && any(!detail$session %in% session)) {
    wrong_session <- which(!detail$session %in% session)[1L]
    stop(session, ": detail session ID disagrees at trial ", detail$cur_trial[wrong_session], call. = FALSE)
  }

  raw_trial <- engagement_id(raw$cur_trial, session, "raw trial")
  detail_trial <- engagement_id(detail$cur_trial, session, "detail trial")
  duplicate <- c(raw_trial[duplicated(raw_trial)], detail_trial[duplicated(detail_trial)])
  unmatched <- c(setdiff(raw_trial, detail_trial), setdiff(detail_trial, raw_trial))
  if (length(duplicate)) stop(session, ": duplicate trial key ", duplicate[1L], call. = FALSE)
  if (length(unmatched)) stop(session, ": unmatched trial key ", unmatched[1L], call. = FALSE)
  detail <- detail[match(raw_trial, detail_trial), , drop = FALSE]

  raw_block <- engagement_id(raw$cur_block, session, "raw block")
  detail_raw_block <- engagement_id(detail$trial_cur_block, session, "detail trial block")
  mapped_block <- engagement_id(detail$block_ix, session, "mapped block")
  disagreement <- which(raw_block != detail_raw_block)
  if (length(disagreement)) {
    stop(session, ": raw and detail block keys disagree at trial ", raw_trial[disagreement[1L]], call. = FALSE)
  }
  mapping <- unique(data.frame(raw_block = raw_block, mapped_block = mapped_block))
  duplicate <- which(duplicated(mapping$raw_block) | duplicated(mapping$mapped_block))
  if (length(duplicate)) {
    row <- duplicate[1L]
    stop(session, ": ambiguous mapping for raw block ", mapping$raw_block[row],
         " or frozen block ", mapping$mapped_block[row], call. = FALSE)
  }

  missing_blocks <- setdiff(audit$block_ix, mapped_block)
  if (length(missing_blocks)) stop(session, ": missing frozen block ", missing_blocks[1L], call. = FALSE)
  extra <- setdiff(mapped_block, audit$block_ix)
  if (length(extra)) {
    terminals <- c("CT016_2026-05-10_170741" = 79L, "CT024_2026-05-25_173624" = 64L,
                   "CT024_2026-06-03_143126" = 54L)
    terminal <- tail(rle(mapped_block)$values, 1L)
    if (length(extra) != 1L || !session %in% names(terminals) || extra != terminals[[session]] ||
        extra != terminal || !length(audit$block_ix) || any(extra <= audit$block_ix) ||
        sum(rle(mapped_block)$values == extra) != 1L) {
      stop(session, ": unexpected extra terminal block ", extra[1L], call. = FALSE)
    }
    message(session, ": skipped extra terminal block ", extra)
  }

  in_scope <- mapped_block %in% audit$block_ix
  raw <- raw[in_scope, , drop = FALSE]
  side <- detail$correct_side[in_scope]
  block <- mapped_block[in_scope]
  side_by_block <- unique(data.frame(block_ix = block, side = side))
  invalid_side <- which(!side_by_block$side %in% c("left", "right") | duplicated(side_by_block$block_ix))
  if (length(invalid_side)) {
    stop(session, ": ambiguous correct side for block ", side_by_block$block_ix[invalid_side[1L]], call. = FALSE)
  }
  observed_side <- side_by_block$side[match(blocks$block_ix, side_by_block$block_ix)]
  side_disagreement <- which(is.na(observed_side) | observed_side != as.character(blocks$side))
  if (length(side_disagreement)) {
    stop(session, ": correct side disagrees with frozen block ", blocks$block_ix[side_disagreement[1L]], call. = FALSE)
  }

  manual <- read_engagement_manual_flag(raw)
  trials <- data.frame(
    mouse = rep(owner$mouse[[1L]], nrow(raw)), session = rep(session, nrow(raw)),
    cur_trial = raw_trial[in_scope], block_ix = block, correct_side = side,
    action = raw$action, state = raw$state, correct = suppressWarnings(as.numeric(raw$correct)),
    reward = suppressWarnings(as.numeric(raw$reward)), experimenter_reward_given = manual,
    start_time = suppressWarnings(as.numeric(raw$start_time)), choice_time = suppressWarnings(as.numeric(raw$choice_time))
  )
  if ("trial_outcome" %in% names(raw)) trials$trial_outcome <- raw$trial_outcome
  attr(trials, "owner") <- owner[c("mouse", "session")]
  trials
}

# Args: character path to one session CSV and required column names. Returns
# raw text columns in file order with legacy missing markers converted to NA.
read_engagement_csv <- function(path, required) {
  rows <- utils::read.csv(path, colClasses = "character", na.strings = c("", "NA", "None", "NaN", "nan"))
  missing_columns <- setdiff(required, names(rows))
  if (length(missing_columns)) {
    stop(basename(path), ": missing columns ", paste(missing_columns, collapse = ", "), call. = FALSE)
  }
  rows
}

# Args: one text column of trial or block IDs and the diagnostic session and
# key labels. Returns nonnegative, unitless integer IDs or a key-specific error.
engagement_id <- function(values, session, key) {
  ids <- suppressWarnings(as.numeric(values))
  bad <- which(!is.finite(ids) | ids < 0 | ids > .Machine$integer.max | ids != floor(ids))
  if (length(bad)) stop(session, ": invalid ", key, " key ", values[bad[1L]], call. = FALSE)
  as.integer(ids)
}

# Args: raw trial frame (text columns). Returns one numeric manual flag per
# attempt, with NA where neither alias confirms a value or both disagree.
read_engagement_manual_flag <- function(raw) {
  modern <- "experimenter_reward_given" %in% names(raw)
  legacy <- "give_reward" %in% names(raw)
  if (!modern && !legacy) return(rep(NA_real_, nrow(raw)))
  if (!modern) return(suppressWarnings(as.numeric(raw$give_reward)))
  flags <- suppressWarnings(as.numeric(raw$experimenter_reward_given))
  if (legacy) {
    old_flags <- suppressWarnings(as.numeric(raw$give_reward))
    conflict <- xor(is.na(flags), is.na(old_flags)) | (!is.na(flags) & !is.na(old_flags) & flags != old_flags)
    flags[conflict] <- NA_real_
  }
  flags
}
