# ============================================================
# 06_stacking_and_final_model_fitting.R
# Framingham CVD ML Study - Peer Review Revision
#
# Purpose:
#
#   PART A
#   1. Load leakage-free OOF probabilities from Script 05
#   2. Fit logistic-regression stacking meta-learner using
#      OOF probabilities ONLY
#   3. Examine meta-learner coefficients and redundancy
#
#   PART B
#   4. Load frozen full training and independent test sets
#   5. Learn preprocessing parameters from FULL TRAINING only
#   6. Apply SMOTENC to FULL TRAINING only
#   7. Fit all nine final base models
#   8. Generate independent test-set probabilities
#   9. Generate stacked test-set probability
#  10. Save all models, preprocessing objects and predictions
#
# IMPORTANT:
#
#   - Test outcomes are NOT used for fitting
#   - No model-performance metrics are calculated here
#   - No threshold optimization is performed here
#   - No calibration model is fitted here
#   - No model selection occurs here
#   - The stacking meta-learner is trained ONLY from OOF
#     probabilities generated in Script 05
#
# Final independent evaluation will occur in Script 07.
# ============================================================


# ------------------------------------------------------------
# 0. SETUP
# ------------------------------------------------------------

required_packages <- c(
  "here",
  "dplyr",
  "readr",
  "tibble",
  "purrr",
  "recipes",
  "themis",
  "randomForest",
  "rpart",
  "xgboost",
  "e1071",
  "nnet",
  "class",
  "ada"
)

missing_packages <- required_packages[
  !sapply(
    required_packages,
    requireNamespace,
    quietly = TRUE
  )
]

if (length(missing_packages) > 0) {
  
  install.packages(
    missing_packages,
    repos = "https://cloud.r-project.org"
  )
}

invisible(
  lapply(
    required_packages,
    library,
    character.only = TRUE
  )
)

options(
  dplyr.summarise.inform = FALSE,
  scipen = 999
)

set.seed(42)

cat("\n============================================\n")
cat("STACKING & FINAL MODEL FITTING\n")
cat("============================================\n\n")


# ------------------------------------------------------------
# 1. CREATE OUTPUT DIRECTORIES
# ------------------------------------------------------------

dir.create(
  here::here("artifacts"),
  showWarnings = FALSE
)

dir.create(
  here::here("tables"),
  showWarnings = FALSE
)

dir.create(
  here::here("logs"),
  showWarnings = FALSE
)


# ------------------------------------------------------------
# 2. DEFINE VARIABLES / MODEL NAMES
# ------------------------------------------------------------

id_var <- "RANDID"
outcome_var <- "CVD"

continuous_vars <- c(
  "AGE",
  "TOTCHOL",
  "SYSBP",
  "DIABP",
  "BMI",
  "HEARTRTE",
  "GLUCOSE",
  "CIGPDAY"
)

categorical_vars <- c(
  "SEX",
  "CURSMOKE",
  "DIABETES",
  "BPMEDS",
  "PREVHYP"
)

final_predictors <- c(
  continuous_vars,
  categorical_vars
)

model_names <- c(
  "Logistic",
  "RandomForest",
  "DecisionTree",
  "XGBoost",
  "SVM",
  "NeuralNet",
  "kNN",
  "AdaBoost",
  "NaiveBayes"
)


# ============================================================
# PART A
# FIT STACKING META-LEARNER FROM TRAINING OOF PREDICTIONS
# ============================================================


# ------------------------------------------------------------
# 3. LOAD OOF PREDICTIONS
# ------------------------------------------------------------

oof_path <- here::here(
  "artifacts",
  "base_model_oof_predictions.rds"
)

if (!file.exists(oof_path)) {
  
  stop(
    paste0(
      "Missing:\n",
      oof_path,
      "\nRun Script 05 first."
    ),
    call. = FALSE
  )
}

oof <- readRDS(
  oof_path
)

cat(
  "OOF participants loaded: ",
  nrow(oof),
  "\n",
  sep = ""
)


# ------------------------------------------------------------
# 4. VALIDATE OOF OBJECT
# ------------------------------------------------------------

required_oof_vars <- c(
  "RANDID",
  "CVD",
  model_names
)

missing_oof_vars <- setdiff(
  required_oof_vars,
  names(oof)
)

if (length(missing_oof_vars) > 0) {
  
  stop(
    "OOF object missing variables: ",
    paste(
      missing_oof_vars,
      collapse = ", "
    ),
    call. = FALSE
  )
}

if (nrow(oof) != 3104) {
  
  stop(
    "Expected 3,104 OOF participants; found ",
    nrow(oof),
    ".",
    call. = FALSE
  )
}

if (anyDuplicated(oof$RANDID)) {
  
  stop(
    "Duplicate RANDID found in OOF data.",
    call. = FALSE
  )
}

if (
  anyNA(
    oof[
      model_names
    ]
  )
) {
  
  stop(
    "Missing OOF model probabilities detected.",
    call. = FALSE
  )
}

oof$CVD <- factor(
  oof$CVD,
  levels = c("No", "Yes")
)

if (anyNA(oof$CVD)) {
  
  stop(
    "Unexpected CVD coding in OOF data.",
    call. = FALSE
  )
}


# ------------------------------------------------------------
# 5. META-LEARNER INPUT MATRIX
# ------------------------------------------------------------

meta_training <- oof %>%
  dplyr::select(
    CVD,
    dplyr::all_of(
      model_names
    )
  )


# ------------------------------------------------------------
# 6. FIT LOGISTIC STACKING META-LEARNER
# ------------------------------------------------------------
#
# IMPORTANT:
# Each probability entering this model is an OOF probability:
# the corresponding participant was not used to fit the base
# model generating that probability.

set.seed(42)

meta_fit <- stats::glm(
  CVD ~ .,
  data = meta_training,
  family = stats::binomial(
    link = "logit"
  )
)

cat(
  "\nLogistic stacking meta-learner fitted ",
  "using OOF probabilities only.\n"
)


# ------------------------------------------------------------
# 7. META-LEARNER COEFFICIENT TABLE
# ------------------------------------------------------------
#
# These coefficients describe weighting within the stacking
# model. They should NOT be interpreted as clinical predictor
# effects because the predictors here are model probabilities.

meta_coef_raw <- summary(
  meta_fit
)$coefficients

meta_coefficients <- tibble::tibble(
  Term = rownames(
    meta_coef_raw
  ),
  
  Estimate = meta_coef_raw[
    ,
    "Estimate"
  ],
  
  Std_Error = meta_coef_raw[
    ,
    "Std. Error"
  ],
  
  z_value = meta_coef_raw[
    ,
    "z value"
  ],
  
  p_value = meta_coef_raw[
    ,
    "Pr(>|z|)"
  ]
) %>%
  dplyr::mutate(
    CI_Lower = Estimate -
      1.96 * Std_Error,
    
    CI_Upper = Estimate +
      1.96 * Std_Error
  )

cat(
  "\n============================================\n"
)

cat(
  "STACKING META-LEARNER COEFFICIENTS\n"
)

cat(
  "============================================\n"
)

print(
  meta_coefficients,
  n = Inf
)

readr::write_csv(
  meta_coefficients,
  here::here(
    "tables",
    "stacking_meta_learner_coefficients.csv"
  )
)


# ------------------------------------------------------------
# 8. REDUNDANCY / COLLINEARITY DIAGNOSTICS
# ------------------------------------------------------------
#
# Base-model probabilities can be highly correlated.
# We describe this rather than automatically deleting models,
# because all nine models were prespecified components of the
# stacking architecture.


# Pairwise correlations
meta_correlation <- stats::cor(
  oof[
    model_names
  ],
  method = "pearson"
)

meta_correlation_table <- as.data.frame(
  meta_correlation
) %>%
  tibble::rownames_to_column(
    "Model"
  )

readr::write_csv(
  meta_correlation_table,
  here::here(
    "tables",
    "stacking_oof_probability_correlations.csv"
  )
)


# Maximum absolute off-diagonal correlation
cor_temp <- abs(
  meta_correlation
)

diag(cor_temp) <- NA_real_

max_abs_correlation <- max(
  cor_temp,
  na.rm = TRUE
)


# Condition number of meta-predictor design matrix
meta_x <- stats::model.matrix(
  ~ .,
  data = oof[
    model_names
  ]
)

meta_condition_number <- kappa(
  meta_x,
  exact = TRUE
)

redundancy_summary <- tibble::tibble(
  
  Metric = c(
    "Maximum absolute pairwise probability correlation",
    "Meta-predictor design-matrix condition number"
  ),
  
  Value = c(
    max_abs_correlation,
    meta_condition_number
  )
)

cat(
  "\n============================================\n"
)

cat(
  "META-LEARNER REDUNDANCY DIAGNOSTICS\n"
)

cat(
  "============================================\n"
)

print(
  redundancy_summary
)

readr::write_csv(
  redundancy_summary,
  here::here(
    "tables",
    "stacking_redundancy_diagnostics.csv"
  )
)


# ------------------------------------------------------------
# 9. FITTED OOF STACKED PROBABILITIES
# ------------------------------------------------------------
#
# These are useful for TRAINING-only threshold derivation in a
# later script.
#
# They are NOT independent-test results.

oof$Stacked <- as.numeric(
  stats::predict(
    meta_fit,
    newdata = oof[
      model_names
    ],
    type = "response"
  )
)

if (
  anyNA(
    oof$Stacked
  )
) {
  
  stop(
    "NA stacked OOF probabilities generated.",
    call. = FALSE
  )
}

if (
  any(
    oof$Stacked < 0 |
    oof$Stacked > 1
  )
) {
  
  stop(
    "Stacked OOF probabilities outside [0,1].",
    call. = FALSE
  )
}

saveRDS(
  oof,
  here::here(
    "artifacts",
    "oof_predictions_with_stacked.rds"
  )
)

readr::write_csv(
  oof,
  here::here(
    "tables",
    "oof_predictions_with_stacked.csv"
  )
)


# ------------------------------------------------------------
# 10. SAVE META-LEARNER
# ------------------------------------------------------------

saveRDS(
  meta_fit,
  here::here(
    "artifacts",
    "stacking_meta_learner.rds"
  )
)


# ============================================================
# PART B
# FINAL BASE-MODEL FITTING ON COMPLETE TRAINING COHORT
# ============================================================


# ------------------------------------------------------------
# 11. LOAD FROZEN TRAIN / TEST PARTITIONS
# ------------------------------------------------------------

train_path <- here::here(
  "artifacts",
  "train_raw_frozen.rds"
)

test_path <- here::here(
  "artifacts",
  "test_raw_frozen.rds"
)

if (
  !file.exists(train_path) ||
  !file.exists(test_path)
) {
  
  stop(
    "Frozen train/test datasets missing. ",
    "Run Script 03 first.",
    call. = FALSE
  )
}

train_raw <- readRDS(
  train_path
)

test_raw <- readRDS(
  test_path
)

cat(
  "\nFrozen full training N: ",
  nrow(train_raw),
  "\n",
  sep = ""
)

cat(
  "Frozen independent test N: ",
  nrow(test_raw),
  "\n",
  sep = ""
)


# ------------------------------------------------------------
# 12. CRITICAL PARTICIPANT OVERLAP CHECK
# ------------------------------------------------------------

participant_overlap <- intersect(
  train_raw$RANDID,
  test_raw$RANDID
)

if (
  length(
    participant_overlap
  ) > 0
) {
  
  stop(
    "Participant overlap detected between final ",
    "training and test sets.",
    call. = FALSE
  )
}

cat(
  "Train/test participant overlap: 0\n"
)


# ------------------------------------------------------------
# 13. CONFIRM OOF IDS MATCH FULL TRAINING IDS
# ------------------------------------------------------------

if (
  !setequal(
    oof$RANDID,
    train_raw$RANDID
  )
) {
  
  stop(
    "OOF participants do not exactly match frozen ",
    "training participants.",
    call. = FALSE
  )
}


# ------------------------------------------------------------
# 14. STANDARDIZE OUTCOME LEVELS
# ------------------------------------------------------------

train_raw$CVD <- factor(
  train_raw$CVD,
  levels = c("No", "Yes")
)

test_raw$CVD <- factor(
  test_raw$CVD,
  levels = c("No", "Yes")
)

if (
  anyNA(
    train_raw$CVD
  ) ||
  anyNA(
    test_raw$CVD
  )
) {
  
  stop(
    "Unexpected CVD coding in train/test data.",
    call. = FALSE
  )
}


# ------------------------------------------------------------
# 15. LOAD RECIPE TEMPLATES
# ------------------------------------------------------------

unscaled_recipe_path <- here::here(
  "artifacts",
  "recipe_template_smotenc.rds"
)

scaled_recipe_path <- here::here(
  "artifacts",
  "recipe_template_scaled_smotenc.rds"
)

if (
  !file.exists(
    unscaled_recipe_path
  ) ||
  !file.exists(
    scaled_recipe_path
  )
) {
  
  stop(
    "Recipe templates missing. ",
    "Run Script 04 first.",
    call. = FALSE
  )
}

recipe_unscaled_template <- readRDS(
  unscaled_recipe_path
)

recipe_scaled_template <- readRDS(
  scaled_recipe_path
)


# ------------------------------------------------------------
# 16. REMOVE IDENTIFIER BEFORE PREPROCESSING
# ------------------------------------------------------------

train_model_raw <- train_raw %>%
  dplyr::select(
    -RANDID
  )

test_model_raw <- test_raw %>%
  dplyr::select(
    -RANDID
  )


# ------------------------------------------------------------
# 17. PREP FINAL UNSCALED RECIPE USING FULL TRAINING ONLY
# ------------------------------------------------------------

set.seed(11042)

final_recipe_unscaled <- recipes::prep(
  recipe_unscaled_template,
  training = train_model_raw,
  retain = TRUE
)


# Training data after:
#   median/mode imputation
#   + SMOTENC
#
# juice() applies all training recipe steps.

final_train_unscaled <- recipes::juice(
  final_recipe_unscaled
)


# Test data after:
#   training-derived imputation
#
# SMOTENC is skipped because skip = TRUE.

final_test_unscaled <- recipes::bake(
  final_recipe_unscaled,
  new_data = test_model_raw
)


# ------------------------------------------------------------
# 18. PREP FINAL SCALED RECIPE USING FULL TRAINING ONLY
# ------------------------------------------------------------

set.seed(11042)

final_recipe_scaled <- recipes::prep(
  recipe_scaled_template,
  training = train_model_raw,
  retain = TRUE
)

final_train_scaled <- recipes::juice(
  final_recipe_scaled
)

final_test_scaled <- recipes::bake(
  final_recipe_scaled,
  new_data = test_model_raw
)


# ------------------------------------------------------------
# 19. PREPROCESSING VALIDATION
# ------------------------------------------------------------

if (
  nrow(
    final_test_unscaled
  ) !=
  nrow(
    test_raw
  )
) {
  
  stop(
    "Independent test-set size changed after ",
    "unscaled preprocessing.",
    call. = FALSE
  )
}

if (
  nrow(
    final_test_scaled
  ) !=
  nrow(
    test_raw
  )
) {
  
  stop(
    "Independent test-set size changed after ",
    "scaled preprocessing.",
    call. = FALSE
  )
}


if (
  anyNA(
    final_train_unscaled[
      final_predictors
    ]
  ) ||
  anyNA(
    final_test_unscaled[
      final_predictors
    ]
  )
) {
  
  stop(
    "Missing predictor values remain after ",
    "final unscaled preprocessing.",
    call. = FALSE
  )
}


if (
  anyNA(
    final_train_scaled[
      final_predictors
    ]
  ) ||
  anyNA(
    final_test_scaled[
      final_predictors
    ]
  )
) {
  
  stop(
    "Missing predictor values remain after ",
    "final scaled preprocessing.",
    call. = FALSE
  )
}


# ------------------------------------------------------------
# 20. PREPROCESSING AUDIT
# ------------------------------------------------------------

final_preprocessing_audit <- tibble::tibble(
  
  Metric = c(
    "Original full-training participants",
    "Training observations after SMOTENC - unscaled",
    "Training observations after SMOTENC - scaled",
    "Independent test participants",
    "Test observations after unscaled preprocessing",
    "Test observations after scaled preprocessing",
    "Missing predictors in processed unscaled training",
    "Missing predictors in processed unscaled test",
    "Missing predictors in processed scaled training",
    "Missing predictors in processed scaled test"
  ),
  
  Value = c(
    nrow(
      train_raw
    ),
    
    nrow(
      final_train_unscaled
    ),
    
    nrow(
      final_train_scaled
    ),
    
    nrow(
      test_raw
    ),
    
    nrow(
      final_test_unscaled
    ),
    
    nrow(
      final_test_scaled
    ),
    
    sum(
      is.na(
        final_train_unscaled[
          final_predictors
        ]
      )
    ),
    
    sum(
      is.na(
        final_test_unscaled[
          final_predictors
        ]
      )
    ),
    
    sum(
      is.na(
        final_train_scaled[
          final_predictors
        ]
      )
    ),
    
    sum(
      is.na(
        final_test_scaled[
          final_predictors
        ]
      )
    )
  )
)

cat(
  "\n============================================\n"
)

cat(
  "FINAL PREPROCESSING AUDIT\n"
)

cat(
  "============================================\n"
)

print(
  final_preprocessing_audit
)

readr::write_csv(
  final_preprocessing_audit,
  here::here(
    "tables",
    "final_preprocessing_audit.csv"
  )
)


# ------------------------------------------------------------
# 21. FULL-TRAINING CLASS BALANCE AUDIT
# ------------------------------------------------------------

final_class_balance <- dplyr::bind_rows(
  
  tibble::tibble(
    Dataset =
      "Original full training",
    
    No = sum(
      train_raw$CVD == "No"
    ),
    
    Yes = sum(
      train_raw$CVD == "Yes"
    )
  ),
  
  tibble::tibble(
    Dataset =
      "Training after SMOTENC",
    
    No = sum(
      final_train_unscaled$CVD == "No"
    ),
    
    Yes = sum(
      final_train_unscaled$CVD == "Yes"
    )
  ),
  
  tibble::tibble(
    Dataset =
      "Independent test",
    
    No = sum(
      test_raw$CVD == "No"
    ),
    
    Yes = sum(
      test_raw$CVD == "Yes"
    )
  )
  
) %>%
  dplyr::mutate(
    
    Total =
      No + Yes,
    
    CVD_Prevalence_pct =
      round(
        100 *
          Yes /
          Total,
        2
      )
  )

cat(
  "\n============================================\n"
)

cat(
  "FINAL CLASS BALANCE AUDIT\n"
)

cat(
  "============================================\n"
)

print(
  final_class_balance
)

readr::write_csv(
  final_class_balance,
  here::here(
    "tables",
    "final_training_class_balance.csv"
  )
)


# ============================================================
# 22. HELPER: DESIGN-MATRIX ALIGNMENT
# ============================================================

make_aligned_matrix <- function(
    train_df,
    new_df
) {
  
  train_x <- stats::model.matrix(
    ~ . - 1,
    data = train_df
  )
  
  new_x <- stats::model.matrix(
    ~ . - 1,
    data = new_df
  )
  
  missing_in_new <- setdiff(
    colnames(
      train_x
    ),
    colnames(
      new_x
    )
  )
  
  if (
    length(
      missing_in_new
    ) > 0
  ) {
    
    missing_matrix <- matrix(
      0,
      nrow = nrow(
        new_x
      ),
      ncol = length(
        missing_in_new
      )
    )
    
    colnames(
      missing_matrix
    ) <- missing_in_new
    
    new_x <- cbind(
      new_x,
      missing_matrix
    )
  }
  
  extra_in_new <- setdiff(
    colnames(
      new_x
    ),
    colnames(
      train_x
    )
  )
  
  if (
    length(
      extra_in_new
    ) > 0
  ) {
    
    new_x <- new_x[
      ,
      !colnames(
        new_x
      ) %in% extra_in_new,
      drop = FALSE
    ]
  }
  
  new_x <- new_x[
    ,
    colnames(
      train_x
    ),
    drop = FALSE
  ]
  
  list(
    train = train_x,
    new = new_x
  )
}


# ============================================================
# 23. HELPER: EXTRACT YES PROBABILITY
# ============================================================

extract_yes_probability <- function(
    pred_object
) {
  
  if (
    is.numeric(
      pred_object
    ) &&
    is.null(
      dim(
        pred_object
      )
    )
  ) {
    
    return(
      as.numeric(
        pred_object
      )
    )
  }
  
  
  if (
    is.matrix(
      pred_object
    ) ||
    is.data.frame(
      pred_object
    )
  ) {
    
    pred_object <- as.matrix(
      pred_object
    )
    
    if (
      !is.null(
        colnames(
          pred_object
        )
      ) &&
      "Yes" %in%
      colnames(
        pred_object
      )
    ) {
      
      return(
        as.numeric(
          pred_object[
            ,
            "Yes"
          ]
        )
      )
    }
    
    
    if (
      ncol(
        pred_object
      ) == 2
    ) {
      
      return(
        as.numeric(
          pred_object[
            ,
            2
          ]
        )
      )
    }
    
    
    if (
      ncol(
        pred_object
      ) == 1
    ) {
      
      return(
        as.numeric(
          pred_object[
            ,
            1
          ]
        )
      )
    }
  }
  
  stop(
    "Unable to extract positive-class probability.",
    call. = FALSE
  )
}


# ============================================================
# 24. HELPER: VALIDATE PROBABILITIES
# ============================================================

validate_probability <- function(
    p,
    expected_n,
    model_name
) {
  
  p <- as.numeric(
    p
  )
  
  if (
    length(
      p
    ) != expected_n
  ) {
    
    stop(
      model_name,
      ": probability vector length is ",
      length(p),
      "; expected ",
      expected_n,
      ".",
      call. = FALSE
    )
  }
  
  
  if (
    anyNA(
      p
    )
  ) {
    
    stop(
      model_name,
      ": missing probabilities detected.",
      call. = FALSE
    )
  }
  
  
  if (
    any(
      !is.finite(
        p
      )
    )
  ) {
    
    stop(
      model_name,
      ": non-finite probabilities detected.",
      call. = FALSE
    )
  }
  
  
  if (
    any(
      p < -1e-8 |
      p > 1 + 1e-8
    )
  ) {
    
    stop(
      model_name,
      ": probability outside [0,1].",
      call. = FALSE
    )
  }
  
  
  p <- pmin(
    pmax(
      p,
      0
    ),
    1
  )
  
  return(
    p
  )
}


# ============================================================
# 25. FIT FINAL LOGISTIC REGRESSION
# ============================================================

cat(
  "\nFitting final Logistic Regression...\n"
)

set.seed(12001)

final_logistic <- stats::glm(
  CVD ~ .,
  data = final_train_unscaled,
  family = stats::binomial(
    link = "logit"
  )
)

prob_logistic_test <- stats::predict(
  final_logistic,
  newdata = final_test_unscaled,
  type = "response"
)

prob_logistic_test <- validate_probability(
  prob_logistic_test,
  nrow(
    test_raw
  ),
  "Logistic"
)


# ============================================================
# 26. FIT FINAL RANDOM FOREST
# ============================================================

cat(
  "Fitting final Random Forest...\n"
)

rf_mtry <- floor(
  sqrt(
    length(
      final_predictors
    )
  )
)

set.seed(12002)

final_rf <- randomForest::randomForest(
  CVD ~ .,
  data = final_train_unscaled,
  ntree = 500,
  mtry = rf_mtry,
  nodesize = 1,
  importance = TRUE
)

prob_rf_test <- predict(
  final_rf,
  newdata = final_test_unscaled,
  type = "prob"
)[
  ,
  "Yes"
]

prob_rf_test <- validate_probability(
  prob_rf_test,
  nrow(
    test_raw
  ),
  "RandomForest"
)


# ============================================================
# 27. FIT FINAL DECISION TREE
# ============================================================

cat(
  "Fitting final Decision Tree...\n"
)

set.seed(12003)

final_tree <- rpart::rpart(
  CVD ~ .,
  data = final_train_unscaled,
  method = "class",
  control = rpart::rpart.control(
    cp = 0.01,
    minsplit = 20,
    maxdepth = 30
  )
)

prob_tree_test <- predict(
  final_tree,
  newdata = final_test_unscaled,
  type = "prob"
)[
  ,
  "Yes"
]

prob_tree_test <- validate_probability(
  prob_tree_test,
  nrow(
    test_raw
  ),
  "DecisionTree"
)


# ============================================================
# 28. FIT FINAL XGBOOST
# ============================================================

cat(
  "Fitting final XGBoost...\n"
)


xgb_train_df <- final_train_unscaled %>%
  dplyr::select(
    -CVD
  )

xgb_test_df <- final_test_unscaled %>%
  dplyr::select(
    -CVD
  )

xgb_matrix <- make_aligned_matrix(
  xgb_train_df,
  xgb_test_df
)

xgb_y <- ifelse(
  final_train_unscaled$CVD == "Yes",
  1,
  0
)

dtrain <- xgboost::xgb.DMatrix(
  data = xgb_matrix$train,
  label = xgb_y
)

set.seed(12004)

final_xgb <- xgboost::xgb.train(
  
  params = list(
    objective = "binary:logistic",
    eval_metric = "auc",
    max_depth = 4,
    eta = 0.1,
    subsample = 1,
    colsample_bytree = 1
  ),
  
  data = dtrain,
  
  nrounds = 150,
  
  verbose = 0
)

prob_xgb_test <- predict(
  final_xgb,
  newdata = xgb_matrix$new
)

prob_xgb_test <- validate_probability(
  prob_xgb_test,
  nrow(
    test_raw
  ),
  "XGBoost"
)

xgb_feature_names <- colnames(
  xgb_matrix$train
)


# ============================================================
# 29. FIT FINAL SUPPORT VECTOR MACHINE
# ============================================================

cat(
  "Fitting final Support Vector Machine...\n"
)


svm_train_df <- final_train_scaled %>%
  dplyr::select(
    -CVD
  )

svm_test_df <- final_test_scaled %>%
  dplyr::select(
    -CVD
  )

svm_matrix <- make_aligned_matrix(
  svm_train_df,
  svm_test_df
)

svm_gamma <- 1 /
  ncol(
    svm_matrix$train
  )

set.seed(12005)

final_svm <- e1071::svm(
  
  x = svm_matrix$train,
  
  y = final_train_scaled$CVD,
  
  type = "C-classification",
  
  kernel = "radial",
  
  cost = 1,
  
  gamma = svm_gamma,
  
  probability = TRUE,
  
  scale = FALSE
)

svm_prediction <- predict(
  final_svm,
  svm_matrix$new,
  probability = TRUE
)

svm_probability_matrix <- attr(
  svm_prediction,
  "probabilities"
)

prob_svm_test <- extract_yes_probability(
  svm_probability_matrix
)

prob_svm_test <- validate_probability(
  prob_svm_test,
  nrow(
    test_raw
  ),
  "SVM"
)

svm_feature_names <- colnames(
  svm_matrix$train
)


# ============================================================
# 30. FIT FINAL NEURAL NETWORK
# ============================================================

cat(
  "Fitting final Neural Network...\n"
)

set.seed(12006)

final_nn <- nnet::nnet(
  
  CVD ~ .,
  
  data = final_train_scaled,
  
  size = 5,
  
  decay = 0.1,
  
  maxit = 200,
  
  trace = FALSE
)

nn_test_raw <- predict(
  final_nn,
  newdata = final_test_scaled,
  type = "raw"
)

prob_nn_test <- extract_yes_probability(
  nn_test_raw
)

prob_nn_test <- validate_probability(
  prob_nn_test,
  nrow(
    test_raw
  ),
  "NeuralNet"
)


# ============================================================
# 31. PREPARE FINAL kNN TRAINING / TEST MATRICES
# ============================================================

cat(
  "Generating final kNN probabilities...\n"
)


knn_train_df <- final_train_scaled %>%
  dplyr::select(
    -CVD
  )

knn_test_df <- final_test_scaled %>%
  dplyr::select(
    -CVD
  )

knn_matrix <- make_aligned_matrix(
  knn_train_df,
  knn_test_df
)

set.seed(12007)

final_knn_prediction <- class::knn(
  
  train = knn_matrix$train,
  
  test = knn_matrix$new,
  
  cl = final_train_scaled$CVD,
  
  k = 5,
  
  prob = TRUE
)

knn_vote_probability <- attr(
  final_knn_prediction,
  "prob"
)

prob_knn_test <- ifelse(
  final_knn_prediction == "Yes",
  knn_vote_probability,
  1 - knn_vote_probability
)

prob_knn_test <- validate_probability(
  prob_knn_test,
  nrow(
    test_raw
  ),
  "kNN"
)

knn_feature_names <- colnames(
  knn_matrix$train
)


# ============================================================
# 32. FIT FINAL ADABOOST
# ============================================================

cat(
  "Fitting final AdaBoost...\n"
)

set.seed(12008)

final_ada <- ada::ada(
  
  CVD ~ .,
  
  data = final_train_unscaled,
  
  iter = 100,
  
  nu = 0.1,
  
  type = "discrete"
)

ada_test_raw <- predict(
  final_ada,
  newdata = final_test_unscaled,
  type = "prob"
)

prob_ada_test <- extract_yes_probability(
  ada_test_raw
)

prob_ada_test <- validate_probability(
  prob_ada_test,
  nrow(
    test_raw
  ),
  "AdaBoost"
)


# ============================================================
# 33. FIT FINAL NAIVE BAYES
# ============================================================

cat(
  "Fitting final Naive Bayes...\n"
)

set.seed(12009)

final_nb <- e1071::naiveBayes(
  
  CVD ~ .,
  
  data = final_train_unscaled,
  
  laplace = 0
)

nb_test_raw <- predict(
  final_nb,
  newdata = final_test_unscaled,
  type = "raw"
)

prob_nb_test <- extract_yes_probability(
  nb_test_raw
)

prob_nb_test <- validate_probability(
  prob_nb_test,
  nrow(
    test_raw
  ),
  "NaiveBayes"
)


# ============================================================
# 34. CREATE NINE-MODEL INDEPENDENT TEST PROBABILITY MATRIX
# ============================================================

test_probabilities <- tibble::tibble(
  
  RANDID =
    test_raw$RANDID,
  
  CVD =
    test_raw$CVD,
  
  Logistic =
    prob_logistic_test,
  
  RandomForest =
    prob_rf_test,
  
  DecisionTree =
    prob_tree_test,
  
  XGBoost =
    prob_xgb_test,
  
  SVM =
    prob_svm_test,
  
  NeuralNet =
    prob_nn_test,
  
  kNN =
    prob_knn_test,
  
  AdaBoost =
    prob_ada_test,
  
  NaiveBayes =
    prob_nb_test
)


# ------------------------------------------------------------
# 35. VALIDATE NINE BASE TEST PROBABILITIES
# ------------------------------------------------------------

base_test_missing <- tibble::tibble(
  
  Model =
    model_names,
  
  Missing_n =
    vapply(
      test_probabilities[
        model_names
      ],
      function(x) {
        sum(
          is.na(
            x
          )
        )
      },
      integer(1)
    )
)

if (
  any(
    base_test_missing$
    Missing_n > 0
  )
) {
  
  stop(
    "Missing independent test probabilities detected.",
    call. = FALSE
  )
}


# ============================================================
# 36. GENERATE STACKED INDEPENDENT TEST PROBABILITY
# ============================================================
#
# The meta-learner was already fitted using OOF probabilities.
#
# We now pass the nine independent-test base-model probabilities
# through that fixed meta-learner.
#
# Test outcomes are NOT involved in this prediction.

meta_test_input <- test_probabilities %>%
  dplyr::select(
    dplyr::all_of(
      model_names
    )
  )

prob_stacked_test <- as.numeric(
  stats::predict(
    meta_fit,
    newdata = meta_test_input,
    type = "response"
  )
)

prob_stacked_test <- validate_probability(
  prob_stacked_test,
  nrow(
    test_raw
  ),
  "Stacked"
)

test_probabilities$Stacked <-
  prob_stacked_test


# ============================================================
# 37. FINAL PREDICTION DIMENSION CHECK
# ============================================================

final_prediction_check <- tibble::tibble(
  
  Metric = c(
    "Independent test participants",
    "Test probability rows",
    "Unique RANDID values",
    "Base models",
    "Stacked models",
    "Total probability columns",
    "Rows with complete probabilities"
  ),
  
  Value = c(
    nrow(
      test_raw
    ),
    
    nrow(
      test_probabilities
    ),
    
    dplyr::n_distinct(
      test_probabilities$RANDID
    ),
    
    9,
    
    1,
    
    10,
    
    sum(
      stats::complete.cases(
        test_probabilities[
          c(
            model_names,
            "Stacked"
          )
        ]
      )
    )
  )
)

cat(
  "\n============================================\n"
)

cat(
  "FINAL TEST-PREDICTION CHECK\n"
)

cat(
  "============================================\n"
)

print(
  final_prediction_check
)


# ============================================================
# 38. TEST PROBABILITY RANGE AUDIT
# ============================================================
#
# This does NOT use the test outcome.
# It merely verifies technical validity of predictions.

all_model_names <- c(
  model_names,
  "Stacked"
)

test_probability_ranges <- purrr::map_dfr(
  
  all_model_names,
  
  function(m) {
    
    tibble::tibble(
      
      Model = m,
      
      Min = min(
        test_probabilities[[m]]),
      
      Median = stats::median(
        test_probabilities[[m]]),
      
      Mean = mean(
        test_probabilities[[m]]),
      
      Max = max(
        test_probabilities[[m]]
      )
    )
  }
)

cat(
  "\n============================================\n"
)

cat(
  "TEST PROBABILITY RANGE AUDIT\n"
)

cat(
  "============================================\n"
)

print(
  test_probability_ranges,
  width = Inf
)

readr::write_csv(
  test_probability_ranges,
  here::here(
    "tables",
    "test_probability_ranges_pre_evaluation.csv"
  )
)


# ============================================================
# 39. SAVE INDEPENDENT TEST PROBABILITIES
# ============================================================

saveRDS(
  test_probabilities,
  here::here(
    "artifacts",
    "final_test_probabilities.rds"
  )
)

readr::write_csv(
  test_probabilities,
  here::here(
    "tables",
    "final_test_probabilities.csv"
  )
)


# ============================================================
# 40. SAVE FINAL BASE MODELS
# ============================================================

final_base_models <- list(
  
  Logistic =
    final_logistic,
  
  RandomForest =
    final_rf,
  
  DecisionTree =
    final_tree,
  
  XGBoost =
    final_xgb,
  
  SVM =
    final_svm,
  
  NeuralNet =
    final_nn,
  
  AdaBoost =
    final_ada,
  
  NaiveBayes =
    final_nb
)

saveRDS(
  final_base_models,
  here::here(
    "artifacts",
    "final_base_models.rds"
  )
)


# ============================================================
# 41. SAVE kNN COMPONENTS
# ============================================================
#
# kNN has no conventional fitted model object.
# Save the processed training matrix and labels instead.

final_knn_components <- list(
  
  train_matrix =
    knn_matrix$train,
  
  train_outcome =
    final_train_scaled$CVD,
  
  k =
    5,
  
  feature_names =
    knn_feature_names
)

saveRDS(
  final_knn_components,
  here::here(
    "artifacts",
    "final_knn_components.rds"
  )
)


# ============================================================
# 42. SAVE PREPROCESSING OBJECTS
# ============================================================

saveRDS(
  final_recipe_unscaled,
  here::here(
    "artifacts",
    "final_recipe_unscaled.rds"
  )
)

saveRDS(
  final_recipe_scaled,
  here::here(
    "artifacts",
    "final_recipe_scaled.rds"
  )
)


# ============================================================
# 43. SAVE MATRIX FEATURE DEFINITIONS
# ============================================================

matrix_feature_definitions <- list(
  
  xgboost =
    xgb_feature_names,
  
  svm =
    svm_feature_names,
  
  knn =
    knn_feature_names
)

saveRDS(
  matrix_feature_definitions,
  here::here(
    "artifacts",
    "matrix_feature_definitions.rds"
  )
)


# ============================================================
# 44. SAVE COMPLETE FINAL MODEL BUNDLE FOR REVISION
# ============================================================
#
# IMPORTANT:
# This is a REVISION artifact only.
# It does NOT replace the existing deployment bundle.

revision_model_bundle <- list(
  
  base_models =
    final_base_models,
  
  knn_components =
    final_knn_components,
  
  meta_learner =
    meta_fit,
  
  unscaled_recipe =
    final_recipe_unscaled,
  
  scaled_recipe =
    final_recipe_scaled,
  
  matrix_features =
    matrix_feature_definitions,
  
  final_predictors =
    final_predictors,
  
  continuous_predictors =
    continuous_vars,
  
  categorical_predictors =
    categorical_vars,
  
  training_n =
    nrow(
      train_raw
    ),
  
  independent_test_n =
    nrow(
      test_raw
    ),
  
  smotenc =
    list(
      neighbors = 5,
      over_ratio = 1
    ),
  
  random_seed =
    42,
  
  status =
    paste(
      "Peer-review revision model bundle.",
      "Not connected to existing deployed Shiny application."
    )
)

saveRDS(
  revision_model_bundle,
  here::here(
    "artifacts",
    "revision_model_bundle.rds"
  )
)


# ============================================================
# 45. SAVE STACKING / FITTING METADATA
# ============================================================

script06_metadata <- list(
  
  meta_training_source =
    "5-fold OOF probabilities from Script 05",
  
  meta_training_n =
    nrow(
      oof
    ),
  
  meta_model =
    "Binomial logistic regression",
  
  final_training_n =
    nrow(
      train_raw
    ),
  
  independent_test_n =
    nrow(
      test_raw
    ),
  
  final_training_class_prevalence =
    mean(
      train_raw$CVD == "Yes"
    ),
  
  smotenc_training_prevalence =
    mean(
      final_train_unscaled$CVD == "Yes"
    ),
  
  independent_test_used_for_model_fitting =
    FALSE,
  
  independent_test_used_for_threshold_selection =
    FALSE,
  
  independent_test_used_for_performance_evaluation =
    FALSE,
  
  threshold_optimization_performed =
    FALSE,
  
  calibration_performed =
    FALSE
)

saveRDS(
  script06_metadata,
  here::here(
    "artifacts",
    "script06_metadata.rds"
  )
)


# ============================================================
# 46. SAVE SESSION INFORMATION
# ============================================================

writeLines(
  capture.output(
    sessionInfo()
  ),
  here::here(
    "logs",
    "sessionInfo_script06.txt"
  )
)


# ============================================================
# 47. HUMAN-READABLE REPORT
# ============================================================

report_path <- here::here(
  "logs",
  "stacking_and_final_model_fitting_report.txt"
)

sink(
  report_path
)

cat(
  "STACKING AND FINAL MODEL FITTING REPORT\n"
)

cat(
  "=======================================\n\n"
)

cat(
  "OOF participants used for meta-learner: ",
  nrow(oof),
  "\n",
  sep = ""
)

cat(
  "Independent test participants: ",
  nrow(test_raw),
  "\n\n",
  sep = ""
)

cat(
  "Stacking meta-learner:\n",
  "Binomial logistic regression using nine OOF ",
  "base-model probabilities.\n\n",
  sep = ""
)

cat(
  "Meta-learner coefficients:\n"
)

print(
  meta_coefficients
)

cat(
  "\nRedundancy diagnostics:\n"
)

print(
  redundancy_summary
)

cat(
  "\nFinal preprocessing audit:\n"
)

print(
  final_preprocessing_audit
)

cat(
  "\nFinal training class balance:\n"
)

print(
  final_class_balance
)

cat(
  "\nFinal test-prediction check:\n"
)

print(
  final_prediction_check
)

cat(
  "\nTest probability ranges:\n"
)

print(
  test_probability_ranges
)

cat(
  "\nIMPORTANT:\n"
)

cat(
  "No test-set performance metrics were calculated.\n"
)

cat(
  "No threshold optimization was performed.\n"
)

cat(
  "No calibration model was fitted.\n"
)

cat(
  "The independent test outcome has not been used ",
  "for any modelling decision in this script.\n"
)

sink()


# ============================================================
# 48. FINAL CONSOLE SUMMARY
# ============================================================

cat(
  "\n============================================\n"
)

cat(
  "SCRIPT 06 COMPLETE\n"
)

cat(
  "============================================\n\n"
)

cat(
  "Meta-learner training participants: ",
  nrow(oof),
  "\n",
  sep = ""
)

cat(
  "Full-training participants: ",
  nrow(train_raw),
  "\n",
  sep = ""
)

cat(
  "Independent test participants: ",
  nrow(test_raw),
  "\n",
  sep = ""
)

cat(
  "Base-model test probabilities: 9\n"
)

cat(
  "Stacked-model test probabilities: 1\n"
)

cat(
  "Total models ready for independent evaluation: 10\n\n"
)

cat(
  "Main artifacts created:\n",
  "  artifacts/stacking_meta_learner.rds\n",
  "  artifacts/oof_predictions_with_stacked.rds\n",
  "  artifacts/final_test_probabilities.rds\n",
  "  artifacts/final_base_models.rds\n",
  "  artifacts/final_knn_components.rds\n",
  "  artifacts/final_recipe_unscaled.rds\n",
  "  artifacts/final_recipe_scaled.rds\n",
  "  artifacts/revision_model_bundle.rds\n\n",
  sep = ""
)

cat(
  "Existing deployed Shiny application: UNCHANGED\n\n"
)

cat(
  "Independent test-set performance evaluated: NO\n"
)

cat(
  "Threshold optimization performed: NO\n"
)

cat(
  "Calibration analysis performed: NO\n\n"
)

cat(
  "Next step:\n",
  "Script 07 - independent test-set evaluation, including ",
  "ROC-AUC with 95% CI, PR-AUC, classification metrics, ",
  "Brier score and calibration assessment.\n"
)