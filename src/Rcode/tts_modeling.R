# Scientific computations for session and population trials-to-switch models.

for (.tts_model_frame in rev(sys.frames())) {
  if (!is.null(.tts_model_frame$ofile)) {
    .tts_model_directory <- dirname(normalizePath(.tts_model_frame$ofile, mustWork = TRUE))
    break
  }
}
source(file.path(.tts_model_directory, "source_utils.R"), local = TRUE)
source_rcode("tts_data.R")
rm(.tts_model_frame, .tts_model_directory)

# Fit the side-free and side-interaction elastic-net descriptions of one session.
#
# Args:
#   block_df: data.frame(n_blocks,n_columns), raw CSV-like or prepared block rows.
#     Required identity/count columns are documented by prepare_tts_blocks().
#     TTS is trials before first correct choice; nrew is preceding rewarded trials.
#   seed: required nonnegative integer scalar for balanced shuffled folds.
#   alpha: numeric(1) in [0,1], elastic-net mixing parameter; default 0.5.
#   min_valid_blocks: integer(1) >=3; default 5 eligible blocks before fitting.
# Returns:
#   list(blocks,audit,parameters,predictions,cv,status,meta). blocks/audit retain
#   the preparation contract and original units. parameters has four rows (two
#   formulas x two penalties), original-scale numeric coefficients and residual
#   metrics; intercept/reward_slope are reference-coded b0/bR. Predictions have
#   one row per eligible block/formula/penalty successfully fit, with row_id,
#   mouse/session, tts,nrew,side,predicted_tts,residual (observed - predicted).
#   cv contains folds(row_id,fold_id) shared by formulas and curves(model_formula,
#   lambda,cvm,cvsd); MSE units are trials squared. status has one row/formula,
#   with explicit skipped/error codes and messages/warnings. Skipped parameters
#   are numeric NA; no invented side parameters. meta records parameters/units.
# Limitations: descriptive in-sample residual SD; not future-block prediction or
#   evidence that low/high reward sensitivity establishes a cognitive strategy.
fit_session_tts <- function(block_df, seed, alpha = 0.5, min_valid_blocks = 5L) {
  if (missing(seed)) stop("seed is required for reproducible session fits.")
  if (length(seed) != 1L || !is.finite(seed) || seed < 0 || seed != floor(seed) ||
      seed > .Machine$integer.max) stop("seed must be a nonnegative integer scalar.")
  if (length(alpha) != 1L || !is.finite(alpha) || alpha < 0 || alpha > 1) {
    stop("alpha must be between zero and one.")
  }
  if (length(min_valid_blocks) != 1L || !is.finite(min_valid_blocks) ||
      min_valid_blocks < 3L || min_valid_blocks != floor(min_valid_blocks)) {
    stop("min_valid_blocks must be an integer >=3.")
  }
  prepared <- prepare_tts_blocks(block_df)
  blocks <- prepared$blocks
  if (length(unique(prepared$audit$session)) > 1L) stop("fit_session_tts requires one session.")
  mouse <- if (nrow(prepared$audit)) prepared$audit$mouse[1] else NA_character_
  session <- if (nrow(prepared$audit)) prepared$audit$session[1] else NA_character_
  n_valid <- nrow(blocks)
  formulas <- c("rewards_only", "rewards_x_side")
  folds <- if (n_valid >= min_valid_blocks) make_block_cv_folds(n_valid, seed) else integer()
  fold_table <- data.frame(row_id = if (length(folds)) blocks$row_id else character(),
                           fold_id = folds, stringsAsFactors = FALSE)
  parameter_rows <- list()
  prediction_rows <- list()
  curve_rows <- list()
  status_rows <- list()
  for (model_formula in formulas) {
    state <- tts_session_fit_status(blocks, model_formula, min_valid_blocks)
    warning_messages <- character()
    model_data <- NULL
    fitted <- NULL
    if (state == "ok") {
      model_data <- prepare_block_residual_model_dataframe(blocks, model_formula)
      fitted <- tryCatch(
        fit_block_glmnet_cv(model_data$x, model_data$y, alpha, folds),
        error = identity
      )
      if (inherits(fitted, "error")) {
        state <- "fit_error"
        warning_messages <- conditionMessage(fitted)
        fitted <- NULL
      } else {
        warning_messages <- fitted$warnings
        curve_rows[[length(curve_rows) + 1L]] <- data.frame(
          model_formula = model_formula, lambda = fitted$fit$lambda,
          cvm = fitted$fit$cvm, cvsd = fitted$fit$cvsd, stringsAsFactors = FALSE
        )
      }
    }
    for (lambda_choice in c("lambda.min", "lambda.1se")) {
      if (is.null(fitted)) {
        parameter <- tts_missing_parameter_row(model_formula, lambda_choice, alpha, n_valid)
      } else {
        extracted <- summarize_block_glmnet_fit(
          fitted, model_data, model_formula, "elastic_net", alpha, lambda_choice
        )
        parameter <- extracted$summary_df
        prediction <- blocks[, c("row_id", "mouse", "session", "tts", "nrew", "side"), drop = FALSE]
        prediction$model_formula <- model_formula
        prediction$lambda_choice <- lambda_choice
        prediction$predicted_tts <- blocks$tts - extracted$residuals
        prediction$residual <- extracted$residuals
        prediction_rows[[length(prediction_rows) + 1L]] <- prediction
      }
      parameter$mouse <- mouse
      parameter$session <- session
      parameter$intercept <- parameter$coefficient_intercept
      parameter$reward_slope <- parameter$coefficient_prev_n_rewarded
      parameter_rows[[length(parameter_rows) + 1L]] <- parameter
    }
    status_rows[[length(status_rows) + 1L]] <- data.frame(
      mouse = mouse, session = session, model_formula = model_formula,
      n_valid_blocks = n_valid, status = state,
      message = paste(warning_messages, collapse = "; "), stringsAsFactors = FALSE
    )
  }
  predictions <- if (length(prediction_rows)) do.call(rbind, prediction_rows) else tts_empty_predictions()
  curves <- if (length(curve_rows)) do.call(rbind, curve_rows) else {
    data.frame(model_formula = character(), lambda = numeric(), cvm = numeric(), cvsd = numeric())
  }
  list(
    blocks = blocks, audit = prepared$audit,
    parameters = do.call(rbind, parameter_rows), predictions = predictions,
    cv = list(folds = fold_table, curves = curves), status = do.call(rbind, status_rows),
    meta = list(generator = "fit_session_tts", analysis_version = "sac_tts_v1",
                seed = seed, alpha = alpha, min_valid_blocks = min_valid_blocks,
                units = c(tts = "trials", nrew = "rewarded trials", residual_sd = "trials"),
                rows = "original session-local block identities; first block excluded",
                residual_definition = "observed minus fitted; sample SD denominator n-1")
  )
}

# Determine whether a session formula is identifiable enough to attempt fitting.
# Args: blocks prepared data.frame(n_valid,p); model_formula character(1);
#   min_valid_blocks integer(1). Counts retain trials/rewarded-trial units.
# Returns: character(1), ok or an explicit skipped-fit status code.
tts_session_fit_status <- function(blocks, model_formula, min_valid_blocks) {
  if (nrow(blocks) < min_valid_blocks) return("insufficient_blocks")
  if (length(unique(blocks$tts)) < 2L) return("constant_response")
  if (length(unique(blocks$nrew)) < 2L) return("constant_rewards")
  if (model_formula == "rewards_x_side") {
    if (length(unique(blocks$side)) < 2L) return("missing_side")
    rewards_by_side <- split(blocks$nrew, blocks$side)
    if (any(lengths(lapply(rewards_by_side, unique)) < 2L)) {
      return("insufficient_side_variation")
    }
  }
  "ok"
}

# Produce numeric missing coefficients/spreads for a skipped scientific fit.
# Args: formula/penalty character(1), alpha numeric(1), n_valid integer(1).
# Returns: one-row parameter data.frame in original coefficient/trial units.
tts_missing_parameter_row <- function(model_formula, lambda_choice, alpha, n_valid) {
  row <- missing_summary_row(model_formula, "elastic_net", alpha, lambda_choice, n_valid)
  numeric_columns <- setdiff(names(row), c("model_formula", "model_type", "lambda_choice"))
  for (column in numeric_columns) row[[column]] <- suppressWarnings(as.numeric(row[[column]]))
  row
}

# Return a typed zero-row prediction table, preserving normal output columns.
# Input: none. Returns: data.frame(0,10); trial/rewarded-trial units as above.
tts_empty_predictions <- function() {
  data.frame(row_id = character(), mouse = character(), session = character(),
             tts = numeric(), nrew = numeric(), side = factor(levels = c("right", "left")),
             model_formula = character(), lambda_choice = character(),
             predicted_tts = numeric(), residual = numeric(), stringsAsFactors = FALSE)
}

# Return the M1-M4 model definitions shared by the population and CV fits.
# Input: none. Returns named character(4) formulas using TTS in choices and
# nrew in previous rewarded trials, both on the original scale.
tts_population_formula_text <- function() {
  c(M1 = "tts ~ nrew * side + (nrew * side | session)",
    M2 = "tts ~ nrew + side + (nrew * side | session)",
    M3 = "tts ~ nrew + side + (nrew + side | session)",
    M4 = "tts ~ nrew + side + (nrew * side | mouse/session)")
}

# Fit the four population mixed-model candidates on identical eligible blocks.
#
# Args:
#   block_df: data.frame(n_blocks,p), raw or prepared rows accepted by
#     prepare_tts_blocks(). TTS is trials; nrew is previous rewarded trials.
# Returns:
#   list(models,comparison,blocks,audit,random_effects,meta). models is named
#   M1-M4, containing ML lmerMod objects or NULL for failed fits. Every model
#   frame uses original row_id as its row names. comparison has one row/model,
#   exact formula, counts, likelihood/AIC/BIC/deltas, convergence/singularity and
#   diagnostic messages. random_effects is long VarCorr output with model_id;
#   variances/covariances follow the units of their corresponding random terms.
#   Models/blocks retain trial units and original block ordering. No model is
#   selected or simplified automatically; failure/singularity remains visible.
fit_population_tts <- function(block_df) {
  if (!requireNamespace("lme4", quietly = TRUE)) stop("lme4 is required for population fits.")
  prepared <- prepare_tts_blocks(block_df)
  blocks <- prepared$blocks
  rownames(blocks) <- blocks$row_id
  formula_text <- tts_population_formula_text()
  models <- stats::setNames(vector("list", length(formula_text)), names(formula_text))
  comparison_rows <- list()
  random_rows <- list()
  for (model_id in names(formula_text)) {
    formula <- stats::as.formula(formula_text[[model_id]], env = baseenv())
    fitted <- fit_tts_mixed_candidate(formula, blocks)
    models[model_id] <- list(fitted$model)
    row <- data.frame(
      model_id = model_id, formula = formula_text[[model_id]], nobs = nrow(blocks),
      n_sessions = length(unique(blocks$session)), n_mice = length(unique(blocks$mouse)),
      n_parameters = NA_integer_, logLik = NA_real_, AIC = NA_real_, BIC = NA_real_,
      converged = FALSE, singular = NA, status = "fit_error",
      message = paste(fitted$messages, collapse = "; "), likelihood_method = "ML",
      stringsAsFactors = FALSE
    )
    if (!is.null(fitted$model)) {
      model <- fitted$model
      log_likelihood <- stats::logLik(model)
      row$n_parameters <- as.integer(attr(log_likelihood, "df"))
      row$logLik <- as.numeric(log_likelihood)
      row$AIC <- stats::AIC(model)
      row$BIC <- stats::BIC(model)
      row$singular <- lme4::isSingular(model)
      convergence_messages <- model@optinfo$conv$lme4$messages
      optimizer_code <- model@optinfo$conv$opt
      nonsingular_messages <- convergence_messages[
        !grepl("singular", convergence_messages, ignore.case = TRUE)
      ]
      row$converged <- (is.null(optimizer_code) || all(optimizer_code == 0)) &&
        !length(nonsingular_messages)
      messages <- unique(c(fitted$messages, convergence_messages))
      if (row$singular) messages <- unique(c(messages, "singular random-effects covariance"))
      row$message <- paste(messages, collapse = "; ")
      row$status <- if (!row$converged) "convergence_warning" else if (row$singular) {
        "singular"
      } else if (length(messages)) "warning" else "ok"
      random <- as.data.frame(lme4::VarCorr(model))
      random$model_id <- model_id
      random_rows[[length(random_rows) + 1L]] <- random
    }
    comparison_rows[[length(comparison_rows) + 1L]] <- row
  }
  comparison <- do.call(rbind, comparison_rows)
  comparison$delta_AIC <- tts_information_criterion_deltas(comparison$AIC)
  comparison$delta_BIC <- tts_information_criterion_deltas(comparison$BIC)
  random_effects <- if (length(random_rows)) do.call(rbind, random_rows) else {
    data.frame(grp = character(), var1 = character(), var2 = character(),
               vcov = numeric(), sdcor = numeric(), model_id = character())
  }
  list(
    models = models, comparison = comparison, blocks = blocks, audit = prepared$audit,
    random_effects = random_effects,
    meta = list(generator = "fit_population_tts", analysis_version = "sac_tts_v1",
                likelihood_method = "ML", units = c(tts = "trials", nrew = "rewarded trials"),
                rows = "identical original block IDs in every candidate model frame",
                limitation = "Gaussian descriptive models; singularity and convergence are reported")
  )
}

# Predict population means and conditional session means without hidden fallback.
#
# Args:
#   fits: whole list returned by fit_population_tts(), including models/blocks.
#   prediction_data: data.frame(n_rows,p) with unique character row_id, mouse,
#     session, finite numeric nrew (rewarded trials), and right/left side.
#     Optional source columns are preserved. Observed TTS is not required.
# Returns:
#   data.frame(n_rows * 8,p), one row per model and prediction_type (population
#   or conditional), with original row keys, predicted_tts in trials, status and
#   message. Unknown session/mouse pairs get NA conditional predictions with
#   unknown_group status, while fixed-effect predictions remain available.
#   Failed models/predictions have explicit fit_error/prediction_error statuses.
predict_population_tts <- function(fits, prediction_data) {
  if (!is.list(fits) || !is.list(fits$models) || !is.data.frame(fits$blocks)) {
    stop("fits must be the whole result returned by fit_population_tts().")
  }
  required <- c("row_id", "mouse", "session", "nrew", "side")
  if (!is.data.frame(prediction_data) || !all(required %in% names(prediction_data))) {
    stop("prediction_data requires row_id, mouse, session, nrew and side.")
  }
  data <- prediction_data
  if (anyNA(data$row_id) || anyDuplicated(data$row_id) || any(!nzchar(data$row_id))) {
    stop("Prediction row_id values must be unique and nonmissing.")
  }
  if (!is.numeric(data$nrew) || any(!is.finite(data$nrew))) {
    stop("Prediction nrew must be finite numeric rewarded-trial counts.")
  }
  data$side <- factor(as.character(data$side), levels = c("right", "left"))
  if (anyNA(data$side)) stop("Prediction side must be right or left.")
  known_pairs <- paste(fits$blocks$mouse, fits$blocks$session, sep = "::")
  known <- paste(data$mouse, data$session, sep = "::") %in% known_pairs
  rows <- list()
  for (model_id in names(fits$models)) {
    model <- fits$models[[model_id]]
    for (prediction_type in c("population", "conditional")) {
      output <- data
      output$model_id <- rep(model_id, nrow(data))
      output$prediction_type <- rep(prediction_type, nrow(data))
      output$predicted_tts <- rep(NA_real_, nrow(data))
      output$status <- rep("ok", nrow(data))
      output$message <- rep("", nrow(data))
      eligible <- rep(TRUE, nrow(data))
      if (is.null(model)) {
        output$status[] <- "fit_error"
        output$message[] <- fits$comparison$message[fits$comparison$model_id == model_id]
        eligible[] <- FALSE
      } else if (prediction_type == "conditional") {
        output$status[!known] <- "unknown_group"
        output$message[!known] <- "Session/mouse pair was not present in the fitted data."
        eligible <- known
      }
      if (any(eligible)) {
        predictions <- tryCatch(
          stats::predict(model, newdata = data[eligible, , drop = FALSE],
                         re.form = if (prediction_type == "population") NA else NULL,
                         allow.new.levels = FALSE),
          error = identity
        )
        if (inherits(predictions, "error")) {
          output$status[eligible] <- "prediction_error"
          output$message[eligible] <- conditionMessage(predictions)
        } else output$predicted_tts[eligible] <- as.numeric(predictions)
      }
      rows[[length(rows) + 1L]] <- output
    }
  }
  do.call(rbind, rows)
}

# Evaluate explicit unbiased exemplar lines on observed blocks.
#
# Args:
#   blocks: prepared data.frame(n_blocks,p), including row_id, tts in trials,
#     and nrew in previous rewarded trials; all source columns are retained.
#   exemplars: data.frame(n_models,4+) with unique nonempty name, finite intercept
#     (trials), reward_slope (trials/rewarded trial), and positive residual_sd
#     (trials). Definitions are explicit; no fitted or HMM parameters are changed.
# Returns:
#   data.frame(n_blocks*n_models,p), with exemplar, predicted_tts, residual
#   (observed minus predicted, trials), normalized_residual (unitless) and the
#   exemplar parameters. Residual means and SDs can be summarized separately.
predict_tts_exemplars <- function(blocks, exemplars) {
  if (!is.data.frame(blocks) || !all(c("row_id", "tts", "nrew") %in% names(blocks)) ||
      !is.numeric(blocks$tts) || !is.numeric(blocks$nrew) ||
      any(!is.finite(blocks$tts)) || any(!is.finite(blocks$nrew))) {
    stop("blocks must contain row_id and finite numeric tts/nrew.")
  }
  required <- c("name", "intercept", "reward_slope", "residual_sd")
  if (!is.data.frame(exemplars) || !all(required %in% names(exemplars)) || !nrow(exemplars)) {
    stop("exemplars requires name, intercept, reward_slope and residual_sd rows.")
  }
  names <- trimws(as.character(exemplars$name))
  if (anyNA(names) || any(!nzchar(names)) || anyDuplicated(names)) {
    stop("Exemplar names must be unique and nonempty.")
  }
  for (column in c("intercept", "reward_slope", "residual_sd")) {
    if (!is.numeric(exemplars[[column]]) || any(!is.finite(exemplars[[column]]))) {
      stop("Exemplar ", column, " must be finite numeric values.")
    }
  }
  if (any(exemplars$residual_sd <= 0)) stop("Exemplar residual_sd must be positive.")
  rows <- list()
  for (index in seq_len(nrow(exemplars))) {
    output <- blocks
    output$exemplar <- rep(names[index], nrow(blocks))
    output$exemplar_intercept <- rep(exemplars$intercept[index], nrow(blocks))
    output$exemplar_reward_slope <- rep(exemplars$reward_slope[index], nrow(blocks))
    output$exemplar_residual_sd <- rep(exemplars$residual_sd[index], nrow(blocks))
    output$predicted_tts <- exemplars$intercept[index] + exemplars$reward_slope[index] * blocks$nrew
    output$residual <- blocks$tts - output$predicted_tts
    output$normalized_residual <- output$residual / exemplars$residual_sd[index]
    rows[[length(rows) + 1L]] <- output
  }
  do.call(rbind, rows)
}

# Fit one exact candidate, collecting diagnostics rather than changing its terms.
# Args: formula R formula; blocks prepared data.frame(n,p) in trial units;
#   control an lmerControl list, defaulting to the historical strict rank check.
# Returns: list(model=lmerMod or NULL, messages=character diagnostics, and
#   identity_failed=logical scalar distinguishing a changed frame from an error).
fit_tts_mixed_candidate <- function(formula, blocks, control = lme4::lmerControl(check.rankX = "stop.deficient")) {
  messages <- character()
  model <- tryCatch(
    withCallingHandlers(
      lme4::lmer(formula, data = blocks, REML = FALSE, na.action = stats::na.fail,
                 contrasts = list(side = stats::contr.treatment(c("right", "left"))),
                 control = control),
      warning = function(condition) {
        messages <<- c(messages, conditionMessage(condition))
        invokeRestart("muffleWarning")
      },
      message = function(condition) {
        messages <<- c(messages, conditionMessage(condition))
        invokeRestart("muffleMessage")
      }
    ),
    error = identity
  )
  identity_failed <- FALSE
  if (inherits(model, "error")) {
    messages <- c(messages, conditionMessage(model))
    model <- NULL
  } else if (!identical(rownames(stats::model.frame(model)), blocks$row_id)) {
    messages <- c(messages, "Model frame changed the eligible observation identities.")
    identity_failed <- TRUE
    model <- NULL
  }
  list(model = model, messages = unique(messages), identity_failed = identity_failed)
}

# Compute deltas over available finite information criteria, preserving missingness.
# Args: values numeric(n_models), AIC or BIC (unitless).
# Returns: numeric(n_models); all NA when no finite fitted value is available.
tts_information_criterion_deltas <- function(values) {
  deltas <- rep(NA_real_, length(values))
  valid <- is.finite(values)
  if (any(valid)) deltas[valid] <- values[valid] - min(values[valid])
  deltas
}
