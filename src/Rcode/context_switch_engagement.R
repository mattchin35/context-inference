# Summarize one session in recorded attempt order.
# Args: trials, data.frame with one row per frozen attempt. Keys are character
# mouse/session and integer cur_trial/block_ix; correct_side is left/right.
# Action codes are 0=right and 1=left; raw state identifies the active side.
# Correct, reward and experimenter_reward_given are binary or missing;
# trial_outcome is an optional character column from modern logs. Start_time
# and choice_time are numeric epoch seconds. The reader attaches owner keys for
# zero-row inputs.
# Returns: session_selections (nine rows with counts, median and IQR in seconds),
# session_counts (one row with attempt counts, manual fraction and the contrast
# in seconds), and trial_flags (one row per incomplete choice, with reason).
summarize_engagement_session <- function(trials) {
  owner <- if (nrow(trials)) trials[1L, c("mouse", "session")] else attr(trials, "owner")
  if (is.null(owner)) owner <- data.frame(mouse = NA_character_, session = NA_character_)
  action <- as.character(trials$action)
  uncoded <- is.na(action) | action %in% c("", "None", "NaN", "nan")
  no_choice <- action %in% "no_choice"
  action_side <- engagement_side(action, state = FALSE)
  state_side <- engagement_side(trials$state, state = TRUE)
  correct_side <- as.character(trials$correct_side)
  chose_correct_side <- !is.na(action_side) & action_side == correct_side
  manual <- trials$experimenter_reward_given %in% 1L
  unassisted <- trials$experimenter_reward_given %in% 0L
  incomplete_candidate <- !uncoded & !no_choice & !manual
  if ("trial_outcome" %in% names(trials)) {
    explicit_choice <- trials$trial_outcome %in% "choice"
    unassisted <- unassisted & explicit_choice
    incomplete_candidate <- incomplete_candidate | explicit_choice
  }
  recorded_choice <- !is.na(action_side) & unassisted

  # Determine first recorded choices from block context before checking timing.
  opening <- which(!duplicated(trials$block_ix))
  block_sides <- correct_side[opening]
  changes <- c(FALSE, block_sides[-1L] != head(block_sides, -1L))
  changed <- trials$block_ix %in% trials$block_ix[opening][which(changes)]
  first_choice <- which(recorded_choice & changed)
  first_choice <- first_choice[!duplicated(trials$block_ix[first_choice])]
  first_correct <- which(recorded_choice & changed & chose_correct_side)
  first_correct <- first_correct[!duplicated(trials$block_ix[first_correct])]

  latency <- trials$choice_time - trials$start_time
  failures <- list(
    missing_or_invalid_action = is.na(action_side),
    unconfirmed_choice_outcome_or_manual_flag = !unassisted,
    missing_or_inconsistent_state = is.na(state_side) | state_side != correct_side,
    missing_or_inconsistent_correctness = !trials$correct %in% c(0L, 1L) |
      (trials$correct %in% 1L) != chose_correct_side,
    missing_or_invalid_reward = !trials$reward %in% c(0L, 1L),
    missing_or_invalid_latency = !is.finite(latency) | latency < 0
  )
  reason <- rep(NA_character_, nrow(trials))
  for (failure in names(failures)) {
    excluded <- which(incomplete_candidate & is.na(reason) & failures[[failure]])
    reason[excluded] <- failure
  }
  eligible <- recorded_choice & is.na(reason)
  flags <- trials[!is.na(reason), c("mouse", "session", "cur_trial"), drop = FALSE]
  flags$reason <- reason[!is.na(reason)]

  # An excluded attempt or a block boundary always breaks adjacency.
  current <- seq_len(nrow(trials))[-1L]
  previous <- current - 1L
  pair <- eligible[current] & eligible[previous] & (trials$block_ix[current] == trials$block_ix[previous])
  current <- current[pair]
  previous <- previous[pair]
  rewarded <- trials$reward[previous] %in% 1L
  correct <- chose_correct_side[previous]
  switched_side <- action_side[current] != action_side[previous]
  selections <- list(
    all_choices = which(eligible),
    first_choice = first_choice[eligible[first_choice]],
    first_correct = first_correct[eligible[first_correct]],
    after_first_correct = current[previous %in% first_correct],
    after_reward = current[correct & rewarded],
    after_omission = current[correct & !rewarded],
    after_incorrect = current[!correct],
    side_switch = current[switched_side],
    side_repeat = current[!switched_side]
  )
  selected <- lapply(selections, function(rows) latency[rows])
  n_timed <- lengths(selected)
  median_s <- vapply(selected, stats::median, numeric(1))
  iqr_s <- vapply(selected, engagement_iqr, numeric(1))
  selection_table <- data.frame(mouse = owner$mouse, session = owner$session,
                                selection = names(selected), n_timed = unname(n_timed),
                                median_s = unname(median_s), iqr_s = unname(iqr_s))
  counts <- data.frame(
    owner, n_attempts = nrow(trials), n_uncoded = sum(uncoded), n_no_choice = sum(no_choice),
    n_incomplete = nrow(flags), n_manual_reward = sum(manual), manual_reward_denominator = nrow(trials),
    manual_reward_fraction = if (nrow(trials)) mean(manual) else NA_real_,
    post_omission_minus_reward_s = median_s[["after_omission"]] - median_s[["after_reward"]],
    n_post_omission = n_timed[["after_omission"]], n_post_reward = n_timed[["after_reward"]]
  )
  list(session_selections = selection_table, session_counts = counts, trial_flags = flags)
}

# Input: none. Returns zero measured rows in each canonical engagement table.
# Timing columns retain seconds, and integer counts remain undefined by absence.
empty_engagement_session_tables <- function() {
  trials <- data.frame(mouse = character(), session = character(), cur_trial = integer(),
    block_ix = integer(), action = character(), state = character(), correct_side = character(),
    correct = integer(), reward = integer(), experimenter_reward_given = integer(),
    start_time = numeric(), choice_time = numeric())
  lapply(summarize_engagement_session(trials), utils::head, 0L)
}

# Args: unitless action codes or state labels (one value per attempt) and a
# logical scalar indicating state labels may be used. Returns left/right/NA.
engagement_side <- function(values, state) {
  right <- if (state) c("0", "0.0", "right", "right_patch") else c("0", "0.0")
  left <- if (state) c("1", "1.0", "left", "left_patch") else c("1", "1.0")
  sides <- rep(NA_character_, length(values))
  sides[values %in% right] <- "right"
  sides[values %in% left] <- "left"
  sides
}

# Args: numeric vector of eligible latencies in seconds. Returns one type-7 IQR
# in seconds, or NA when fewer than two choices are available.
engagement_iqr <- function(values) {
  if (length(values) < 2L) return(NA_real_)
  stats::IQR(values, type = 7L)
}
