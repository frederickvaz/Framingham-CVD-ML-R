
# ============================================================
# 10_complete_case_sensitivity_analysis.R
# Framingham CVD ML Study - Peer Review Revision
#
# Purpose:
#   Complete-case sensitivity analysis using the SAME modelling
#   architecture and hyperparameters as the finalized primary
#   analysis (Scripts 05 and 06), with only one intended change:
#
#   PRIMARY ANALYSIS:
#     fold-specific median/mode imputation
#     + SMOTENC
#     + nine base models
#     + OOF logistic stacking
#
#   SENSITIVITY ANALYSIS:
#     complete-case restriction
#     + NO imputation
#     + SAME SMOTENC strategy
#     + SAME nine base models
#     + SAME OOF logistic stacking architecture
#
# Key safeguards:
#   1. Same frozen participant-level train/test split
#   2. Complete cases defined using the same 13 predictors
#   3. Original fixed 5-fold allocation preserved by RANDID
#      wherever possible after complete-case restriction
#   4. SMOTENC applied only to analysis/training data
#   5. Assessment folds and independent test data never oversampled
#   6. Scaling only for SVM, Neural Net and kNN
#   7. Stacking meta-learner trained only from OOF probabilities
#   8. Independent test set used only after all models are fitted
#   9. MCC computed using double precision to avoid integer overflow
#
# IMPORTANT:
#   - This script does NOT overwrite primary-analysis artifacts
#   - All outputs use the prefix complete_case_
#   - Existing deployed Shiny application is NOT modified
# ============================================================


# ============================================================
# 0. SETUP
# ============================================================

required_packages <- c(
  "here",
  "dplyr",
  "tidyr",
  "readr",
  "tibble",
  "purrr",
  "recipes",
  "themis",
  "pROC",
  "PRROC",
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
cat("SCRIPT 10: COMPLETE-CASE SENSITIVITY ANALYSIS\n")
cat("============================================\n\n")


# ============================================================
# 1. CREATE OUTPUT DIRECTORIES
# ============================================================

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


# ============================================================
# 2. VARIABLE DEFINITIONS
# ============================================================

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

all_model_names <- c(
  model_names,
  "Stacked"
)


# ============================================================
# 3. LOAD SAME FROZEN TRAIN / TEST PARTITIONS
# ============================================================

train_path <- here::here(
  "artifacts",
  "train_raw_frozen.rds"
)

test_path <- here::here(
  "artifacts",
  "test_raw_frozen.rds"
)

if (!file.exists(train_path)) {
  stop(
    "Missing artifacts/train_raw_frozen.rds. Run Script 03 first.",
    call. = FALSE
  )
}

if (!file.exists(test_path)) {
  stop(
    "Missing artifacts/test_raw_frozen.rds. Run Script 03 first.",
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
  "Frozen training participants: ",
  nrow(train_raw),
  "\n",
  sep = ""
)

cat(
  "Frozen independent test participants: ",
  nrow(test_raw),
  "\n\n",
  sep = ""
)


# ============================================================
# 4. VERIFY REQUIRED VARIABLES
# ============================================================

required_vars <- c(
  id_var,
  final_predictors,
  outcome_var
)

missing_train_vars <- setdiff(
  required_vars,
  names(train_raw)
)

missing_test_vars <- setdiff(
  required_vars,
  names(test_raw)
)

if (length(missing_train_vars) > 0) {
  stop(
    "Training data missing variables: ",
    paste(
      missing_train_vars,
      collapse = ", "
    ),
    call. = FALSE
  )
}

if (length(missing_test_vars) > 0) {
  stop(
    "Test data missing variables: ",
    paste(
      missing_test_vars,
      collapse = ", "
    ),
    call. = FALSE
  )
}


# ============================================================
# 5. STANDARDIZE OUTCOME
# ============================================================

train_raw$CVD <- factor(
  train_raw$CVD,
  levels = c(
    "No",
    "Yes"
  )
)

test_raw$CVD <- factor(
  test_raw$CVD,
  levels = c(
    "No",
    "Yes"
  )
)

if (
  anyNA(train_raw$CVD) ||
  anyNA(test_raw$CVD)
) {
  stop(
    "Unexpected CVD coding in frozen datasets.",
    call. = FALSE
  )
}

if (anyDuplicated(train_raw$RANDID)) {
  stop(
    "Duplicate RANDID detected in frozen training data.",
    call. = FALSE
  )
}

if (anyDuplicated(test_raw$RANDID)) {
  stop(
    "Duplicate RANDID detected in frozen test data.",
    call. = FALSE
  )
}

if (
  length(
    intersect(
      train_raw$RANDID,
      test_raw$RANDID
    )
  ) > 0
) {
  stop(
    "Participant overlap detected between frozen train/test sets.",
    call. = FALSE
  )
}


# ============================================================
# 6. COMPLETE-CASE RESTRICTION
# ============================================================
#
# Complete-case status is determined using ONLY the 13 final
# predictors. Outcome and RANDID are retained.
# ============================================================

train_complete_flag <- stats::complete.cases(
  train_raw[
    final_predictors
  ]
)

test_complete_flag <- stats::complete.cases(
  test_raw[
    final_predictors
  ]
)

train_cc <- train_raw[
  train_complete_flag,
  ,
  drop = FALSE
]

test_cc <- test_raw[
  test_complete_flag,
  ,
  drop = FALSE
]


# ============================================================
# 7. COMPLETE-CASE RETENTION SUMMARY
# ============================================================

complete_case_retention <- tibble::tibble(
  Dataset = c(
    "Training",
    "Independent test"
  ),
  Original_N = c(
    nrow(train_raw),
    nrow(test_raw)
  ),
  Complete_Case_N = c(
    nrow(train_cc),
    nrow(test_cc)
  )
) %>%
  dplyr::mutate(
    Excluded_N =
      Original_N -
      Complete_Case_N,
    Excluded_pct =
      round(
        100 *
          Excluded_N /
          Original_N,
        2
      ),
    Retained_pct =
      round(
        100 *
          Complete_Case_N /
          Original_N,
        2
      )
  )

cat(
  "\n============================================\n"
)

cat(
  "COMPLETE-CASE RETENTION\n"
)

cat(
  "============================================\n"
)

print(
  complete_case_retention,
  width = Inf
)

readr::write_csv(
  complete_case_retention,
  here::here(
    "tables",
    "complete_case_retention.csv"
  )
)


# ============================================================
# 8. OUTCOME DISTRIBUTION AFTER COMPLETE-CASE RESTRICTION
# ============================================================

complete_case_outcome_distribution <- dplyr::bind_rows(

  tibble::tibble(
    Dataset = "Complete-case training",
    N = nrow(train_cc),
    CVD_No = sum(train_cc$CVD == "No"),
    CVD_Yes = sum(train_cc$CVD == "Yes")
  ),

  tibble::tibble(
    Dataset = "Complete-case independent test",
    N = nrow(test_cc),
    CVD_No = sum(test_cc$CVD == "No"),
    CVD_Yes = sum(test_cc$CVD == "Yes")
  )

) %>%
  dplyr::mutate(
    CVD_Prevalence_pct =
      round(
        100 *
          CVD_Yes /
          N,
        2
      )
  )

cat(
  "\nComplete-case outcome distribution:\n"
)

print(
  complete_case_outcome_distribution,
  width = Inf
)

readr::write_csv(
  complete_case_outcome_distribution,
  here::here(
    "tables",
    "complete_case_outcome_distribution.csv"
  )
)


# ============================================================
# 9. VERIFY ZERO MISSINGNESS IN COMPLETE-CASE DATA
# ============================================================

if (
  sum(
    is.na(
      train_cc[
        final_predictors
      ]
    )
  ) != 0
) {
  stop(
    "Missing predictor values remain in complete-case training data.",
    call. = FALSE
  )
}

if (
  sum(
    is.na(
      test_cc[
        final_predictors
      ]
    )
  ) != 0
) {
  stop(
    "Missing predictor values remain in complete-case test data.",
    call. = FALSE
  )
}


# ============================================================
# 10. LOAD ORIGINAL FIXED 5-FOLD ASSESSMENT INDICES
# ============================================================
#
# Original folds were generated on the full training cohort.
# We preserve those participant assignments by converting the
# original assessment indices to RANDID lists, then retaining
# only complete-case participants within each fold.
# ============================================================

fold_path <- here::here(
  "artifacts",
  "cv5_assessment_indices.rds"
)

if (!file.exists(fold_path)) {
  stop(
    "Missing artifacts/cv5_assessment_indices.rds. Run Script 04 first.",
    call. = FALSE
  )
}

cv_folds_original <- readRDS(
  fold_path
)

if (length(cv_folds_original) != 5) {
  stop(
    "Expected exactly five original CV folds.",
    call. = FALSE
  )
}

original_fold_ids <- lapply(
  cv_folds_original,
  function(idx) {
    train_raw$RANDID[idx]
  }
)

cv_folds_cc <- lapply(
  original_fold_ids,
  function(ids) {
    which(
      train_cc$RANDID %in% ids
    )
  }
)

if (
  any(
    lengths(cv_folds_cc) == 0
  )
) {
  stop(
    "At least one complete-case CV assessment fold is empty.",
    call. = FALSE
  )
}


# ============================================================
# 11. COMPLETE-CASE FIXED-FOLD AUDIT
# ============================================================

cc_fold_assignment_counts <- integer(
  nrow(train_cc)
)

for (k in seq_along(cv_folds_cc)) {
  cc_fold_assignment_counts[
    cv_folds_cc[[k]]
  ] <- cc_fold_assignment_counts[
    cv_folds_cc[[k]]
  ] + 1L
}

if (
  any(
    cc_fold_assignment_counts != 1L
  )
) {
  stop(
    "Every complete-case training participant must appear in exactly one assessment fold.",
    call. = FALSE
  )
}

complete_case_fold_audit <- purrr::map_dfr(
  seq_along(cv_folds_cc),
  function(k) {

    assessment_idx <- cv_folds_cc[[k]]

    analysis_idx <- setdiff(
      seq_len(
        nrow(train_cc)
      ),
      assessment_idx
    )

    analysis_ids <- train_cc$RANDID[
      analysis_idx
    ]

    assessment_ids <- train_cc$RANDID[
      assessment_idx
    ]

    tibble::tibble(
      Fold = k,
      Analysis_N = length(analysis_idx),
      Assessment_N = length(assessment_idx),
      Analysis_CVD_Yes =
        sum(
          train_cc$CVD[
            analysis_idx
          ] == "Yes"
        ),
      Assessment_CVD_Yes =
        sum(
          train_cc$CVD[
            assessment_idx
          ] == "Yes"
        ),
      Analysis_CVD_Prevalence_pct =
        round(
          100 *
            mean(
              train_cc$CVD[
                analysis_idx
              ] == "Yes"
            ),
          2
        ),
      Assessment_CVD_Prevalence_pct =
        round(
          100 *
            mean(
              train_cc$CVD[
                assessment_idx
              ] == "Yes"
            ),
          2
        ),
      Participant_Overlap_N =
        length(
          intersect(
            analysis_ids,
            assessment_ids
          )
        )
    )
  }
)

cat(
  "\n============================================\n"
)

cat(
  "COMPLETE-CASE FIXED-FOLD AUDIT\n"
)

cat(
  "============================================\n"
)

print(
  complete_case_fold_audit,
  width = Inf
)

if (
  any(
    complete_case_fold_audit$
      Participant_Overlap_N > 0
  )
) {
  stop(
    "Participant leakage detected in complete-case CV folds.",
    call. = FALSE
  )
}

readr::write_csv(
  complete_case_fold_audit,
  here::here(
    "tables",
    "complete_case_fixed_fold_audit.csv"
  )
)


# ============================================================
# 12. BUILD COMPLETE-CASE RECIPE TEMPLATES
# ============================================================
#
# These mirror Script 04/05 architecture but REMOVE imputation.
#
# Unscaled:
#   SMOTENC only
#
# Scaled:
#   SMOTENC + normalization
#
# SMOTENC:
#   neighbors = 5
#   over_ratio = 1
#   skip = TRUE
# ============================================================

train_cc_model <- train_cc %>%
  dplyr::select(
    -RANDID
  )

complete_case_recipe_unscaled <- recipes::recipe(
  CVD ~ .,
  data = train_cc_model
) %>%
  themis::step_smotenc(
    CVD,
    over_ratio = 1,
    neighbors = 5,
    skip = TRUE,
    seed = 42
  )

complete_case_recipe_scaled <- complete_case_recipe_unscaled %>%
  recipes::step_normalize(
    recipes::all_numeric_predictors()
  )


# ============================================================
# 13. RECIPE STEP AUDIT
# ============================================================

recipe_step_names <- function(recipe_object) {
  vapply(
    recipe_object$steps,
    function(x) {
      class(x)[1]
    },
    character(1)
  )
}

complete_case_recipe_step_audit <- dplyr::bind_rows(

  tibble::tibble(
    Recipe = "Complete-case unscaled",
    Step = recipe_step_names(
      complete_case_recipe_unscaled
    )
  ),

  tibble::tibble(
    Recipe = "Complete-case scaled",
    Step = recipe_step_names(
      complete_case_recipe_scaled
    )
  )
)

cat(
  "\nComplete-case recipe step audit:\n"
)

print(
  complete_case_recipe_step_audit,
  width = Inf
)

if (
  any(
    grepl(
      "impute",
      complete_case_recipe_step_audit$Step,
      ignore.case = TRUE
    )
  )
) {
  stop(
    "Imputation step detected in complete-case sensitivity recipe.",
    call. = FALSE
  )
}

readr::write_csv(
  complete_case_recipe_step_audit,
  here::here(
    "tables",
    "complete_case_recipe_step_audit.csv"
  )
)


# ============================================================
# 14. MODEL HYPERPARAMETERS
# ============================================================
#
# EXACTLY MATCHES FINALIZED SCRIPT 05 / SCRIPT 06.
# ============================================================

rf_mtry <- floor(
  sqrt(
    length(
      final_predictors
    )
  )
)

complete_case_hyperparameters <- tibble::tribble(

  ~Model,
  ~Parameter,
  ~Value,

  "Logistic Regression",
  "Family",
  "Binomial-logit",

  "Random Forest",
  "ntree",
  "500",

  "Random Forest",
  "mtry",
  as.character(
    rf_mtry
  ),

  "Random Forest",
  "nodesize",
  "1",

  "Decision Tree",
  "method",
  "class",

  "Decision Tree",
  "cp",
  "0.01",

  "Decision Tree",
  "minsplit",
  "20",

  "Decision Tree",
  "maxdepth",
  "30",

  "XGBoost",
  "objective",
  "binary:logistic",

  "XGBoost",
  "eval_metric",
  "auc",

  "XGBoost",
  "max_depth",
  "4",

  "XGBoost",
  "eta",
  "0.1",

  "XGBoost",
  "nrounds",
  "150",

  "XGBoost",
  "subsample",
  "1",

  "XGBoost",
  "colsample_bytree",
  "1",

  "SVM",
  "kernel",
  "radial",

  "SVM",
  "cost",
  "1",

  "SVM",
  "gamma",
  "1 / number of encoded predictors",

  "Neural Network",
  "hidden units",
  "5",

  "Neural Network",
  "decay",
  "0.1",

  "Neural Network",
  "maxit",
  "200",

  "kNN",
  "k",
  "5",

  "AdaBoost",
  "iter",
  "100",

  "AdaBoost",
  "nu",
  "0.1",

  "AdaBoost",
  "type",
  "discrete",

  "Naive Bayes",
  "laplace",
  "0"
)

readr::write_csv(
  complete_case_hyperparameters,
  here::here(
    "tables",
    "complete_case_model_hyperparameters.csv"
  )
)


# ============================================================
# 15. HELPER: DESIGN-MATRIX ALIGNMENT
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
    colnames(train_x),
    colnames(new_x)
  )

  if (
    length(
      missing_in_new
    ) > 0
  ) {

    missing_matrix <- matrix(
      0,
      nrow = nrow(new_x),
      ncol = length(missing_in_new)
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
    colnames(new_x),
    colnames(train_x)
  )

  if (
    length(
      extra_in_new
    ) > 0
  ) {

    new_x <- new_x[
      ,
      !colnames(new_x) %in%
        extra_in_new,
      drop = FALSE
    ]
  }

  new_x <- new_x[
    ,
    colnames(train_x),
    drop = FALSE
  ]

  list(
    train = train_x,
    new = new_x
  )
}


# ============================================================
# 16. HELPER: EXTRACT POSITIVE-CLASS PROBABILITY
# ============================================================

extract_yes_probability <- function(
    pred_object
) {

  if (
    is.numeric(pred_object) &&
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
    is.matrix(pred_object) ||
      is.data.frame(pred_object)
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
# 17. HELPER: PROBABILITY VALIDATION
# ============================================================

validate_probability <- function(
    p,
    expected_n,
    model_name,
    context = ""
) {

  p <- as.numeric(
    p
  )

  if (
    length(
      p
    ) !=
      expected_n
  ) {
    stop(
      model_name,
      " ",
      context,
      ": probability length = ",
      length(p),
      "; expected = ",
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
      " ",
      context,
      ": NA probabilities detected.",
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
      " ",
      context,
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
      " ",
      context,
      ": probabilities outside [0,1].",
      call. = FALSE
    )
  }

  pmin(
    pmax(
      p,
      0
    ),
    1
  )
}


# ============================================================
# 18. INITIALIZE COMPLETE-CASE OOF MATRIX
# ============================================================

oof_cc <- tibble::tibble(
  RANDID = train_cc$RANDID,
  CVD = train_cc$CVD,
  Logistic = NA_real_,
  RandomForest = NA_real_,
  DecisionTree = NA_real_,
  XGBoost = NA_real_,
  SVM = NA_real_,
  NeuralNet = NA_real_,
  kNN = NA_real_,
  AdaBoost = NA_real_,
  NaiveBayes = NA_real_
)

cc_fold_diagnostics <- list()
cc_fold_auc_list <- list()


# ============================================================
# 19. FIVE-FOLD COMPLETE-CASE OOF LOOP
# ============================================================

cat(
  "\n============================================\n"
)

cat(
  "GENERATING COMPLETE-CASE OOF PREDICTIONS\n"
)

cat(
  "============================================\n"
)

for (
  k in seq_along(
    cv_folds_cc
  )
) {

  cat(
    "\n--------------------------------------------\n"
  )

  cat(
    "Processing complete-case Fold ",
    k,
    " of 5\n",
    sep = ""
  )

  cat(
    "--------------------------------------------\n"
  )

  assessment_idx <- cv_folds_cc[[k]]

  analysis_idx <- setdiff(
    seq_len(
      nrow(train_cc)
    ),
    assessment_idx
  )

  analysis_raw <- train_cc[
    analysis_idx,
    ,
    drop = FALSE
  ]

  assessment_raw <- train_cc[
    assessment_idx,
    ,
    drop = FALSE
  ]

  overlap_ids <- intersect(
    analysis_raw$RANDID,
    assessment_raw$RANDID
  )

  if (
    length(
      overlap_ids
    ) > 0
  ) {
    stop(
      "Participant leakage detected in complete-case Fold ",
      k,
      ".",
      call. = FALSE
    )
  }

  analysis_model <- analysis_raw %>%
    dplyr::select(
      -RANDID
    )

  assessment_model <- assessment_raw %>%
    dplyr::select(
      -RANDID
    )


  # ----------------------------------------------------------
  # 19A. UNSCALED COMPLETE-CASE PREPROCESSING
  # ----------------------------------------------------------

  set.seed(
    1000 + k
  )

  recipe_unscaled <- recipes::prep(
    complete_case_recipe_unscaled,
    training = analysis_model,
    retain = TRUE
  )

  train_unscaled <- recipes::juice(
    recipe_unscaled
  )

  assess_unscaled <- recipes::bake(
    recipe_unscaled,
    new_data = assessment_model
  )


  # ----------------------------------------------------------
  # 19B. SCALED COMPLETE-CASE PREPROCESSING
  # ----------------------------------------------------------

  set.seed(
    1000 + k
  )

  recipe_scaled <- recipes::prep(
    complete_case_recipe_scaled,
    training = analysis_model,
    retain = TRUE
  )

  train_scaled <- recipes::juice(
    recipe_scaled
  )

  assess_scaled <- recipes::bake(
    recipe_scaled,
    new_data = assessment_model
  )


  # ----------------------------------------------------------
  # 19C. PREPROCESSING CHECKS
  # ----------------------------------------------------------

  if (
    nrow(
      assess_unscaled
    ) !=
      nrow(
        assessment_raw
      )
  ) {
    stop(
      "Assessment size changed after complete-case unscaled preprocessing in Fold ",
      k,
      ".",
      call. = FALSE
    )
  }

  if (
    nrow(
      assess_scaled
    ) !=
      nrow(
        assessment_raw
      )
  ) {
    stop(
      "Assessment size changed after complete-case scaled preprocessing in Fold ",
      k,
      ".",
      call. = FALSE
    )
  }

  if (
    anyNA(
      train_unscaled[
        final_predictors
      ]
    ) ||
      anyNA(
        assess_unscaled[
          final_predictors
        ]
      )
  ) {
    stop(
      "Missing values detected after complete-case unscaled preprocessing in Fold ",
      k,
      ".",
      call. = FALSE
    )
  }

  if (
    anyNA(
      train_scaled[
        final_predictors
      ]
    ) ||
      anyNA(
        assess_scaled[
          final_predictors
        ]
      )
  ) {
    stop(
      "Missing values detected after complete-case scaled preprocessing in Fold ",
      k,
      ".",
      call. = FALSE
    )
  }


  # ==========================================================
  # MODEL 1: LOGISTIC REGRESSION
  # ==========================================================

  cat(
    "  Logistic Regression...\n"
  )

  set.seed(
    2000 + k
  )

  model_logit <- stats::glm(
    CVD ~ .,
    data = train_unscaled,
    family = stats::binomial(
      link = "logit"
    )
  )

  p_logit <- stats::predict(
    model_logit,
    newdata = assess_unscaled,
    type = "response"
  )

  p_logit <- validate_probability(
    p_logit,
    nrow(assessment_raw),
    "Logistic",
    paste0(
      "Fold ",
      k
    )
  )


  # ==========================================================
  # MODEL 2: RANDOM FOREST
  # ==========================================================

  cat(
    "  Random Forest...\n"
  )

  set.seed(
    3000 + k
  )

  model_rf <- randomForest::randomForest(
    CVD ~ .,
    data = train_unscaled,
    ntree = 500,
    mtry = rf_mtry,
    nodesize = 1,
    importance = TRUE
  )

  p_rf <- predict(
    model_rf,
    newdata = assess_unscaled,
    type = "prob"
  )[
    ,
    "Yes"
  ]

  p_rf <- validate_probability(
    p_rf,
    nrow(assessment_raw),
    "RandomForest",
    paste0(
      "Fold ",
      k
    )
  )


  # ==========================================================
  # MODEL 3: DECISION TREE
  # ==========================================================

  cat(
    "  Decision Tree...\n"
  )

  set.seed(
    4000 + k
  )

  model_tree <- rpart::rpart(
    CVD ~ .,
    data = train_unscaled,
    method = "class",
    control = rpart::rpart.control(
      cp = 0.01,
      minsplit = 20,
      maxdepth = 30
    )
  )

  p_tree <- predict(
    model_tree,
    newdata = assess_unscaled,
    type = "prob"
  )[
    ,
    "Yes"
  ]

  p_tree <- validate_probability(
    p_tree,
    nrow(assessment_raw),
    "DecisionTree",
    paste0(
      "Fold ",
      k
    )
  )


  # ==========================================================
  # MODEL 4: XGBOOST
  # ==========================================================

  cat(
    "  XGBoost...\n"
  )

  xgb_train_df <- train_unscaled %>%
    dplyr::select(
      -CVD
    )

  xgb_assess_df <- assess_unscaled %>%
    dplyr::select(
      -CVD
    )

  xgb_matrix <- make_aligned_matrix(
    xgb_train_df,
    xgb_assess_df
  )

  xgb_y <- ifelse(
    train_unscaled$CVD == "Yes",
    1,
    0
  )

  dtrain <- xgboost::xgb.DMatrix(
    data = xgb_matrix$train,
    label = xgb_y
  )

  set.seed(
    5000 + k
  )

  model_xgb <- xgboost::xgb.train(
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

  p_xgb <- predict(
    model_xgb,
    newdata = xgb_matrix$new
  )

  p_xgb <- validate_probability(
    p_xgb,
    nrow(assessment_raw),
    "XGBoost",
    paste0(
      "Fold ",
      k
    )
  )


  # ==========================================================
  # MODEL 5: SUPPORT VECTOR MACHINE
  # ==========================================================

  cat(
    "  Support Vector Machine...\n"
  )

  svm_train_df <- train_scaled %>%
    dplyr::select(
      -CVD
    )

  svm_assess_df <- assess_scaled %>%
    dplyr::select(
      -CVD
    )

  svm_matrix <- make_aligned_matrix(
    svm_train_df,
    svm_assess_df
  )

  svm_gamma <- 1 /
    ncol(
      svm_matrix$train
    )

  set.seed(
    6000 + k
  )

  model_svm <- e1071::svm(
    x = svm_matrix$train,
    y = train_scaled$CVD,
    type = "C-classification",
    kernel = "radial",
    cost = 1,
    gamma = svm_gamma,
    probability = TRUE,
    scale = FALSE
  )

  svm_prediction <- predict(
    model_svm,
    svm_matrix$new,
    probability = TRUE
  )

  svm_prob_matrix <- attr(
    svm_prediction,
    "probabilities"
  )

  p_svm <- extract_yes_probability(
    svm_prob_matrix
  )

  p_svm <- validate_probability(
    p_svm,
    nrow(assessment_raw),
    "SVM",
    paste0(
      "Fold ",
      k
    )
  )


  # ==========================================================
  # MODEL 6: NEURAL NETWORK
  # ==========================================================

  cat(
    "  Neural Network...\n"
  )

  set.seed(
    7000 + k
  )

  model_nn <- nnet::nnet(
    CVD ~ .,
    data = train_scaled,
    size = 5,
    decay = 0.1,
    maxit = 200,
    trace = FALSE
  )

  nn_raw <- predict(
    model_nn,
    newdata = assess_scaled,
    type = "raw"
  )

  p_nn <- extract_yes_probability(
    nn_raw
  )

  p_nn <- validate_probability(
    p_nn,
    nrow(assessment_raw),
    "NeuralNet",
    paste0(
      "Fold ",
      k
    )
  )


  # ==========================================================
  # MODEL 7: k-NEAREST NEIGHBOURS
  # ==========================================================

  cat(
    "  k-Nearest Neighbours...\n"
  )

  knn_train_df <- train_scaled %>%
    dplyr::select(
      -CVD
    )

  knn_assess_df <- assess_scaled %>%
    dplyr::select(
      -CVD
    )

  knn_matrix <- make_aligned_matrix(
    knn_train_df,
    knn_assess_df
  )

  set.seed(
    8000 + k
  )

  pred_knn <- class::knn(
    train = knn_matrix$train,
    test = knn_matrix$new,
    cl = train_scaled$CVD,
    k = 5,
    prob = TRUE
  )

  knn_vote_prob <- attr(
    pred_knn,
    "prob"
  )

  p_knn <- ifelse(
    pred_knn == "Yes",
    knn_vote_prob,
    1 -
      knn_vote_prob
  )

  p_knn <- validate_probability(
    p_knn,
    nrow(assessment_raw),
    "kNN",
    paste0(
      "Fold ",
      k
    )
  )


  # ==========================================================
  # MODEL 8: ADABOOST
  # ==========================================================

  cat(
    "  AdaBoost...\n"
  )

  set.seed(
    9000 + k
  )

  model_ada <- ada::ada(
    CVD ~ .,
    data = train_unscaled,
    iter = 100,
    nu = 0.1,
    type = "discrete"
  )

  ada_raw <- predict(
    model_ada,
    newdata = assess_unscaled,
    type = "prob"
  )

  p_ada <- extract_yes_probability(
    ada_raw
  )

  p_ada <- validate_probability(
    p_ada,
    nrow(assessment_raw),
    "AdaBoost",
    paste0(
      "Fold ",
      k
    )
  )


  # ==========================================================
  # MODEL 9: NAIVE BAYES
  # ==========================================================

  cat(
    "  Naive Bayes...\n"
  )

  set.seed(
    10000 + k
  )

  model_nb <- e1071::naiveBayes(
    CVD ~ .,
    data = train_unscaled,
    laplace = 0
  )

  nb_raw <- predict(
    model_nb,
    newdata = assess_unscaled,
    type = "raw"
  )

  p_nb <- extract_yes_probability(
    nb_raw
  )

  p_nb <- validate_probability(
    p_nb,
    nrow(assessment_raw),
    "NaiveBayes",
    paste0(
      "Fold ",
      k
    )
  )


  # ==========================================================
  # 19D. STORE COMPLETE-CASE OOF PREDICTIONS
  # ==========================================================

  oof_cc$Logistic[
    assessment_idx
  ] <- p_logit

  oof_cc$RandomForest[
    assessment_idx
  ] <- p_rf

  oof_cc$DecisionTree[
    assessment_idx
  ] <- p_tree

  oof_cc$XGBoost[
    assessment_idx
  ] <- p_xgb

  oof_cc$SVM[
    assessment_idx
  ] <- p_svm

  oof_cc$NeuralNet[
    assessment_idx
  ] <- p_nn

  oof_cc$kNN[
    assessment_idx
  ] <- p_knn

  oof_cc$AdaBoost[
    assessment_idx
  ] <- p_ada

  oof_cc$NaiveBayes[
    assessment_idx
  ] <- p_nb


  # ==========================================================
  # 19E. FOLD AUC QUALITY CONTROL
  # ==========================================================

  fold_prob_df <- tibble::tibble(
    CVD = assessment_raw$CVD,
    Logistic = p_logit,
    RandomForest = p_rf,
    DecisionTree = p_tree,
    XGBoost = p_xgb,
    SVM = p_svm,
    NeuralNet = p_nn,
    kNN = p_knn,
    AdaBoost = p_ada,
    NaiveBayes = p_nb
  )

  cc_fold_auc_list[[k]] <- purrr::map_dfr(
    model_names,
    function(m) {

      roc_obj <- pROC::roc(
        response = fold_prob_df$CVD,
        predictor = fold_prob_df[[m]],
        levels = c(
          "No",
          "Yes"
        ),
        direction = "<",
        quiet = TRUE
      )

      tibble::tibble(
        Fold = k,
        Model = m,
        AUC =
          as.numeric(
            pROC::auc(
              roc_obj
            )
          )
      )
    }
  )


  # ==========================================================
  # 19F. FOLD DIAGNOSTICS
  # ==========================================================

  cc_fold_diagnostics[[k]] <- tibble::tibble(
    Fold = k,
    Analysis_real_n =
      nrow(
        analysis_raw
      ),
    Analysis_after_SMOTENC_n =
      nrow(
        train_unscaled
      ),
    Assessment_n =
      nrow(
        assessment_raw
      ),
    Analysis_real_CVD_pct =
      round(
        100 *
          mean(
            analysis_raw$CVD == "Yes"
          ),
        2
      ),
    Analysis_after_SMOTENC_CVD_pct =
      round(
        100 *
          mean(
            train_unscaled$CVD == "Yes"
          ),
        2
      ),
    Assessment_CVD_pct =
      round(
        100 *
          mean(
            assessment_raw$CVD == "Yes"
          ),
        2
      ),
    Participant_overlap_n =
      length(
        overlap_ids
      )
  )

  cat(
    "Complete-case Fold ",
    k,
    " completed successfully.\n",
    sep = ""
  )
}


# ============================================================
# 20. COMPLETE-CASE OOF VALIDATION
# ============================================================

oof_missing_summary <- tibble::tibble(
  Model = model_names,
  Missing_n =
    vapply(
      oof_cc[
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

cat(
  "\n============================================\n"
)

cat(
  "COMPLETE-CASE OOF COMPLETENESS CHECK\n"
)

cat(
  "============================================\n"
)

print(
  oof_missing_summary
)

if (
  any(
    oof_missing_summary$
      Missing_n > 0
  )
) {
  stop(
    "Complete-case OOF prediction matrix contains missing probabilities.",
    call. = FALSE
  )
}

if (
  dplyr::n_distinct(
    oof_cc$RANDID
  ) !=
    nrow(
      train_cc
    )
) {
  stop(
    "Complete-case OOF RANDID count does not equal complete-case training N.",
    call. = FALSE
  )
}

saveRDS(
  oof_cc,
  here::here(
    "artifacts",
    "complete_case_base_model_oof_predictions.rds"
  )
)

readr::write_csv(
  oof_cc,
  here::here(
    "tables",
    "complete_case_base_model_oof_predictions.csv"
  )
)

cc_fold_diagnostics_df <- dplyr::bind_rows(
  cc_fold_diagnostics
)

cc_fold_auc_df <- dplyr::bind_rows(
  cc_fold_auc_list
)

readr::write_csv(
  cc_fold_diagnostics_df,
  here::here(
    "tables",
    "complete_case_fold_diagnostics.csv"
  )
)

readr::write_csv(
  cc_fold_auc_df,
  here::here(
    "tables",
    "complete_case_fold_auc.csv"
  )
)


# ============================================================
# 21. FIT COMPLETE-CASE STACKING META-LEARNER
# ============================================================

meta_training_cc <- oof_cc %>%
  dplyr::select(
    CVD,
    dplyr::all_of(
      model_names
    )
  )

set.seed(42)

meta_fit_cc <- stats::glm(
  CVD ~ .,
  data = meta_training_cc,
  family = stats::binomial(
    link = "logit"
  )
)

oof_cc$Stacked <- as.numeric(
  stats::predict(
    meta_fit_cc,
    newdata = oof_cc[
      model_names
    ],
    type = "response"
  )
)

oof_cc$Stacked <- validate_probability(
  oof_cc$Stacked,
  nrow(
    oof_cc
  ),
  "Stacked",
  "OOF"
)

saveRDS(
  meta_fit_cc,
  here::here(
    "artifacts",
    "complete_case_stacking_meta_learner.rds"
  )
)

saveRDS(
  oof_cc,
  here::here(
    "artifacts",
    "complete_case_oof_predictions_with_stacked.rds"
  )
)

readr::write_csv(
  oof_cc,
  here::here(
    "tables",
    "complete_case_oof_predictions_with_stacked.csv"
  )
)


# ============================================================
# 22. FINAL COMPLETE-CASE PREPROCESSING
# ============================================================

train_cc_model <- train_cc %>%
  dplyr::select(
    -RANDID
  )

test_cc_model <- test_cc %>%
  dplyr::select(
    -RANDID
  )

set.seed(11042)

final_recipe_cc_unscaled <- recipes::prep(
  complete_case_recipe_unscaled,
  training = train_cc_model,
  retain = TRUE
)

final_train_cc_unscaled <- recipes::juice(
  final_recipe_cc_unscaled
)

final_test_cc_unscaled <- recipes::bake(
  final_recipe_cc_unscaled,
  new_data = test_cc_model
)

set.seed(11042)

final_recipe_cc_scaled <- recipes::prep(
  complete_case_recipe_scaled,
  training = train_cc_model,
  retain = TRUE
)

final_train_cc_scaled <- recipes::juice(
  final_recipe_cc_scaled
)

final_test_cc_scaled <- recipes::bake(
  final_recipe_cc_scaled,
  new_data = test_cc_model
)

if (
  nrow(
    final_test_cc_unscaled
  ) !=
    nrow(
      test_cc
    )
) {
  stop(
    "Complete-case independent test size changed after unscaled preprocessing.",
    call. = FALSE
  )
}

if (
  nrow(
    final_test_cc_scaled
  ) !=
    nrow(
      test_cc
    )
) {
  stop(
    "Complete-case independent test size changed after scaled preprocessing.",
    call. = FALSE
  )
}

complete_case_final_preprocessing_audit <- tibble::tibble(
  Metric = c(
    "Complete-case training participants before SMOTENC",
    "Training observations after SMOTENC - unscaled",
    "Training observations after SMOTENC - scaled",
    "Complete-case independent test participants",
    "Test observations after unscaled preprocessing",
    "Test observations after scaled preprocessing",
    "Missing predictors in processed unscaled training",
    "Missing predictors in processed unscaled test",
    "Missing predictors in processed scaled training",
    "Missing predictors in processed scaled test"
  ),
  Value = c(
    nrow(train_cc),
    nrow(final_train_cc_unscaled),
    nrow(final_train_cc_scaled),
    nrow(test_cc),
    nrow(final_test_cc_unscaled),
    nrow(final_test_cc_scaled),
    sum(
      is.na(
        final_train_cc_unscaled[
          final_predictors
        ]
      )
    ),
    sum(
      is.na(
        final_test_cc_unscaled[
          final_predictors
        ]
      )
    ),
    sum(
      is.na(
        final_train_cc_scaled[
          final_predictors
        ]
      )
    ),
    sum(
      is.na(
        final_test_cc_scaled[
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
  "FINAL COMPLETE-CASE PREPROCESSING AUDIT\n"
)

cat(
  "============================================\n"
)

print(
  complete_case_final_preprocessing_audit,
  width = Inf
)

readr::write_csv(
  complete_case_final_preprocessing_audit,
  here::here(
    "tables",
    "complete_case_final_preprocessing_audit.csv"
  )
)


# ============================================================
# 23. FIT FINAL COMPLETE-CASE BASE MODELS
# ============================================================

cat(
  "\n============================================\n"
)

cat(
  "FITTING FINAL COMPLETE-CASE MODELS\n"
)

cat(
  "============================================\n"
)


# ------------------------------------------------------------
# Logistic Regression
# ------------------------------------------------------------

cat(
  "Fitting Logistic Regression...\n"
)

set.seed(12001)

final_cc_logistic <- stats::glm(
  CVD ~ .,
  data = final_train_cc_unscaled,
  family = stats::binomial(
    link = "logit"
  )
)

prob_cc_logistic_test <- stats::predict(
  final_cc_logistic,
  newdata = final_test_cc_unscaled,
  type = "response"
)

prob_cc_logistic_test <- validate_probability(
  prob_cc_logistic_test,
  nrow(test_cc),
  "Logistic",
  "independent test"
)


# ------------------------------------------------------------
# Random Forest
# ------------------------------------------------------------

cat(
  "Fitting Random Forest...\n"
)

set.seed(12002)

final_cc_rf <- randomForest::randomForest(
  CVD ~ .,
  data = final_train_cc_unscaled,
  ntree = 500,
  mtry = rf_mtry,
  nodesize = 1,
  importance = TRUE
)

prob_cc_rf_test <- predict(
  final_cc_rf,
  newdata = final_test_cc_unscaled,
  type = "prob"
)[
  ,
  "Yes"
]

prob_cc_rf_test <- validate_probability(
  prob_cc_rf_test,
  nrow(test_cc),
  "RandomForest",
  "independent test"
)


# ------------------------------------------------------------
# Decision Tree
# ------------------------------------------------------------

cat(
  "Fitting Decision Tree...\n"
)

set.seed(12003)

final_cc_tree <- rpart::rpart(
  CVD ~ .,
  data = final_train_cc_unscaled,
  method = "class",
  control = rpart::rpart.control(
    cp = 0.01,
    minsplit = 20,
    maxdepth = 30
  )
)

prob_cc_tree_test <- predict(
  final_cc_tree,
  newdata = final_test_cc_unscaled,
  type = "prob"
)[
  ,
  "Yes"
]

prob_cc_tree_test <- validate_probability(
  prob_cc_tree_test,
  nrow(test_cc),
  "DecisionTree",
  "independent test"
)


# ------------------------------------------------------------
# XGBoost
# ------------------------------------------------------------

cat(
  "Fitting XGBoost...\n"
)

xgb_cc_train_df <- final_train_cc_unscaled %>%
  dplyr::select(
    -CVD
  )

xgb_cc_test_df <- final_test_cc_unscaled %>%
  dplyr::select(
    -CVD
  )

xgb_cc_matrix <- make_aligned_matrix(
  xgb_cc_train_df,
  xgb_cc_test_df
)

xgb_cc_y <- ifelse(
  final_train_cc_unscaled$CVD == "Yes",
  1,
  0
)

dtrain_cc <- xgboost::xgb.DMatrix(
  data = xgb_cc_matrix$train,
  label = xgb_cc_y
)

set.seed(12004)

final_cc_xgb <- xgboost::xgb.train(
  params = list(
    objective = "binary:logistic",
    eval_metric = "auc",
    max_depth = 4,
    eta = 0.1,
    subsample = 1,
    colsample_bytree = 1
  ),
  data = dtrain_cc,
  nrounds = 150,
  verbose = 0
)

prob_cc_xgb_test <- predict(
  final_cc_xgb,
  newdata = xgb_cc_matrix$new
)

prob_cc_xgb_test <- validate_probability(
  prob_cc_xgb_test,
  nrow(test_cc),
  "XGBoost",
  "independent test"
)


# ------------------------------------------------------------
# Support Vector Machine
# ------------------------------------------------------------

cat(
  "Fitting Support Vector Machine...\n"
)

svm_cc_train_df <- final_train_cc_scaled %>%
  dplyr::select(
    -CVD
  )

svm_cc_test_df <- final_test_cc_scaled %>%
  dplyr::select(
    -CVD
  )

svm_cc_matrix <- make_aligned_matrix(
  svm_cc_train_df,
  svm_cc_test_df
)

svm_cc_gamma <- 1 /
  ncol(
    svm_cc_matrix$train
  )

set.seed(12005)

final_cc_svm <- e1071::svm(
  x = svm_cc_matrix$train,
  y = final_train_cc_scaled$CVD,
  type = "C-classification",
  kernel = "radial",
  cost = 1,
  gamma = svm_cc_gamma,
  probability = TRUE,
  scale = FALSE
)

svm_cc_prediction <- predict(
  final_cc_svm,
  svm_cc_matrix$new,
  probability = TRUE
)

svm_cc_probability_matrix <- attr(
  svm_cc_prediction,
  "probabilities"
)

prob_cc_svm_test <- extract_yes_probability(
  svm_cc_probability_matrix
)

prob_cc_svm_test <- validate_probability(
  prob_cc_svm_test,
  nrow(test_cc),
  "SVM",
  "independent test"
)


# ------------------------------------------------------------
# Neural Network
# ------------------------------------------------------------

cat(
  "Fitting Neural Network...\n"
)

set.seed(12006)

final_cc_nn <- nnet::nnet(
  CVD ~ .,
  data = final_train_cc_scaled,
  size = 5,
  decay = 0.1,
  maxit = 200,
  trace = FALSE
)

nn_cc_raw <- predict(
  final_cc_nn,
  newdata = final_test_cc_scaled,
  type = "raw"
)

prob_cc_nn_test <- extract_yes_probability(
  nn_cc_raw
)

prob_cc_nn_test <- validate_probability(
  prob_cc_nn_test,
  nrow(test_cc),
  "NeuralNet",
  "independent test"
)


# ------------------------------------------------------------
# kNN
# ------------------------------------------------------------

cat(
  "Generating kNN predictions...\n"
)

knn_cc_train_df <- final_train_cc_scaled %>%
  dplyr::select(
    -CVD
  )

knn_cc_test_df <- final_test_cc_scaled %>%
  dplyr::select(
    -CVD
  )

knn_cc_matrix <- make_aligned_matrix(
  knn_cc_train_df,
  knn_cc_test_df
)

set.seed(12007)

cc_knn_prediction <- class::knn(
  train = knn_cc_matrix$train,
  test = knn_cc_matrix$new,
  cl = final_train_cc_scaled$CVD,
  k = 5,
  prob = TRUE
)

cc_knn_vote_probability <- attr(
  cc_knn_prediction,
  "prob"
)

prob_cc_knn_test <- ifelse(
  cc_knn_prediction == "Yes",
  cc_knn_vote_probability,
  1 -
    cc_knn_vote_probability
)

prob_cc_knn_test <- validate_probability(
  prob_cc_knn_test,
  nrow(test_cc),
  "kNN",
  "independent test"
)


# ------------------------------------------------------------
# AdaBoost
# ------------------------------------------------------------

cat(
  "Fitting AdaBoost...\n"
)

set.seed(12008)

final_cc_ada <- ada::ada(
  CVD ~ .,
  data = final_train_cc_unscaled,
  iter = 100,
  nu = 0.1,
  type = "discrete"
)

ada_cc_raw <- predict(
  final_cc_ada,
  newdata = final_test_cc_unscaled,
  type = "prob"
)

prob_cc_ada_test <- extract_yes_probability(
  ada_cc_raw
)

prob_cc_ada_test <- validate_probability(
  prob_cc_ada_test,
  nrow(test_cc),
  "AdaBoost",
  "independent test"
)


# ------------------------------------------------------------
# Naive Bayes
# ------------------------------------------------------------

cat(
  "Fitting Naive Bayes...\n"
)

set.seed(12009)

final_cc_nb <- e1071::naiveBayes(
  CVD ~ .,
  data = final_train_cc_unscaled,
  laplace = 0
)

nb_cc_raw <- predict(
  final_cc_nb,
  newdata = final_test_cc_unscaled,
  type = "raw"
)

prob_cc_nb_test <- extract_yes_probability(
  nb_cc_raw
)

prob_cc_nb_test <- validate_probability(
  prob_cc_nb_test,
  nrow(test_cc),
  "NaiveBayes",
  "independent test"
)


# ============================================================
# 24. BUILD COMPLETE-CASE TEST PROBABILITY MATRIX
# ============================================================

cc_test_probabilities <- tibble::tibble(
  RANDID = test_cc$RANDID,
  CVD = test_cc$CVD,
  Logistic = prob_cc_logistic_test,
  RandomForest = prob_cc_rf_test,
  DecisionTree = prob_cc_tree_test,
  XGBoost = prob_cc_xgb_test,
  SVM = prob_cc_svm_test,
  NeuralNet = prob_cc_nn_test,
  kNN = prob_cc_knn_test,
  AdaBoost = prob_cc_ada_test,
  NaiveBayes = prob_cc_nb_test
)

cc_meta_test_input <- cc_test_probabilities %>%
  dplyr::select(
    dplyr::all_of(
      model_names
    )
  )

prob_cc_stacked_test <- as.numeric(
  stats::predict(
    meta_fit_cc,
    newdata = cc_meta_test_input,
    type = "response"
  )
)

prob_cc_stacked_test <- validate_probability(
  prob_cc_stacked_test,
  nrow(test_cc),
  "Stacked",
  "independent test"
)

cc_test_probabilities$Stacked <-
  prob_cc_stacked_test

saveRDS(
  cc_test_probabilities,
  here::here(
    "artifacts",
    "complete_case_test_probabilities.rds"
  )
)

readr::write_csv(
  cc_test_probabilities,
  here::here(
    "tables",
    "complete_case_test_probabilities.csv"
  )
)


# ============================================================
# 25. HELPER: CLASSIFICATION METRICS
# ============================================================
#
# Corrected MCC calculation:
# counts are explicitly converted to double precision before
# multiplication, preventing 32-bit integer overflow.
# ============================================================

classification_metrics <- function(
    truth,
    prob,
    threshold = 0.50
) {

  truth <- factor(
    truth,
    levels = c(
      "No",
      "Yes"
    )
  )

  pred <- factor(
    ifelse(
      prob >= threshold,
      "Yes",
      "No"
    ),
    levels = c(
      "No",
      "Yes"
    )
  )

  tp <- as.numeric(
    sum(
      pred == "Yes" &
        truth == "Yes",
      na.rm = TRUE
    )
  )

  tn <- as.numeric(
    sum(
      pred == "No" &
        truth == "No",
      na.rm = TRUE
    )
  )

  fp <- as.numeric(
    sum(
      pred == "Yes" &
        truth == "No",
      na.rm = TRUE
    )
  )

  fn <- as.numeric(
    sum(
      pred == "No" &
        truth == "Yes",
      na.rm = TRUE
    )
  )

  sensitivity <- if (
    tp + fn == 0
  ) {
    NA_real_
  } else {
    tp /
      (
        tp + fn
      )
  }

  specificity <- if (
    tn + fp == 0
  ) {
    NA_real_
  } else {
    tn /
      (
        tn + fp
      )
  }

  ppv <- if (
    tp + fp == 0
  ) {
    NA_real_
  } else {
    tp /
      (
        tp + fp
      )
  }

  npv <- if (
    tn + fn == 0
  ) {
    NA_real_
  } else {
    tn /
      (
        tn + fn
      )
  }

  total <- tp +
    tn +
    fp +
    fn

  accuracy <- if (
    total == 0
  ) {
    NA_real_
  } else {
    (
      tp + tn
    ) /
      total
  }

  f1_denominator <- 2 *
    tp +
    fp +
    fn

  f1 <- if (
    f1_denominator == 0
  ) {
    NA_real_
  } else {
    2 *
      tp /
      f1_denominator
  }

  balanced_accuracy <- if (
    is.na(sensitivity) ||
      is.na(specificity)
  ) {
    NA_real_
  } else {
    (
      sensitivity +
        specificity
    ) /
      2
  }

  mcc_denominator <- sqrt(
    (tp + fp) *
      (tp + fn) *
      (tn + fp) *
      (tn + fn)
  )

  mcc <- if (
    !is.finite(
      mcc_denominator
    ) ||
      mcc_denominator == 0
  ) {
    NA_real_
  } else {
    (
      tp *
        tn -
        fp *
        fn
    ) /
      mcc_denominator
  }

  tibble::tibble(
    Threshold = threshold,
    TP = tp,
    TN = tn,
    FP = fp,
    FN = fn,
    Accuracy = accuracy,
    Sensitivity = sensitivity,
    Specificity = specificity,
    PPV = ppv,
    NPV = npv,
    F1 = f1,
    MCC = mcc,
    Balanced_Accuracy =
      balanced_accuracy
  )
}


# ============================================================
# 26. HELPER: ROC-AUC WITH 95% CI
# ============================================================

roc_auc_metrics <- function(
    truth,
    prob
) {

  roc_obj <- pROC::roc(
    response = truth,
    predictor = prob,
    levels = c(
      "No",
      "Yes"
    ),
    direction = "<",
    quiet = TRUE
  )

  auc_value <- as.numeric(
    pROC::auc(
      roc_obj
    )
  )

  auc_ci <- as.numeric(
    pROC::ci.auc(
      roc_obj,
      method = "delong"
    )
  )

  tibble::tibble(
    ROC_AUC = auc_value,
    ROC_AUC_CI_Lower =
      auc_ci[1],
    ROC_AUC_CI_Upper =
      auc_ci[3]
  )
}


# ============================================================
# 27. HELPER: PR-AUC
# ============================================================

pr_auc_metric <- function(
    truth,
    prob
) {

  positive_scores <- prob[
    truth == "Yes"
  ]

  negative_scores <- prob[
    truth == "No"
  ]

  pr_obj <- PRROC::pr.curve(
    scores.class0 =
      positive_scores,
    scores.class1 =
      negative_scores,
    curve = FALSE
  )

  as.numeric(
    pr_obj$auc.integral
  )
}


# ============================================================
# 28. HELPER: BRIER SCORE
# ============================================================

brier_score <- function(
    truth,
    prob
) {

  y <- ifelse(
    truth == "Yes",
    1,
    0
  )

  mean(
    (
      prob -
        y
    )^2
  )
}


# ============================================================
# 29. COMPLETE-CASE INDEPENDENT TEST PERFORMANCE
# ============================================================

complete_case_model_performance <- purrr::map_dfr(
  all_model_names,
  function(m) {

    prob <- cc_test_probabilities[[m]]

    roc_result <- roc_auc_metrics(
      truth = cc_test_probabilities$CVD,
      prob = prob
    )

    pr_auc_value <- pr_auc_metric(
      truth = cc_test_probabilities$CVD,
      prob = prob
    )

    brier_value <- brier_score(
      truth = cc_test_probabilities$CVD,
      prob = prob
    )

    class_result <- classification_metrics(
      truth = cc_test_probabilities$CVD,
      prob = prob,
      threshold = 0.50
    )

    dplyr::bind_cols(
      tibble::tibble(
        Model = m,
        PR_AUC = pr_auc_value,
        Brier_Score = brier_value
      ),
      roc_result,
      class_result
    )
  }
) %>%
  dplyr::select(
    Model,
    ROC_AUC,
    ROC_AUC_CI_Lower,
    ROC_AUC_CI_Upper,
    PR_AUC,
    Brier_Score,
    dplyr::everything()
  ) %>%
  dplyr::arrange(
    dplyr::desc(
      ROC_AUC
    )
  )

cat(
  "\n============================================\n"
)

cat(
  "COMPLETE-CASE INDEPENDENT TEST PERFORMANCE\n"
)

cat(
  "============================================\n"
)

print(
  complete_case_model_performance,
  width = Inf,
  n = Inf
)

readr::write_csv(
  complete_case_model_performance,
  here::here(
    "tables",
    "complete_case_model_performance.csv"
  )
)

saveRDS(
  complete_case_model_performance,
  here::here(
    "artifacts",
    "complete_case_model_performance.rds"
  )
)


# ============================================================
# 30. VERIFY MCC VALUES
# ============================================================

mcc_audit <- complete_case_model_performance %>%
  dplyr::select(
    Model,
    TP,
    TN,
    FP,
    FN,
    MCC
  )

cat(
  "\n============================================\n"
)

cat(
  "COMPLETE-CASE MCC AUDIT\n"
)

cat(
  "============================================\n"
)

print(
  mcc_audit,
  width = Inf,
  n = Inf
)

if (
  anyNA(
    complete_case_model_performance$MCC
  )
) {
  warning(
    paste0(
      "At least one complete-case MCC remains NA. ",
      "This is acceptable only if a confusion-matrix ",
      "marginal is zero; inspect complete_case_mcc_audit.csv."
    )
  )
}

readr::write_csv(
  mcc_audit,
  here::here(
    "tables",
    "complete_case_mcc_audit.csv"
  )
)


# ============================================================
# 31. PRIMARY VS COMPLETE-CASE PERFORMANCE
# ============================================================

primary_performance_path <- here::here(
  "tables",
  "publication_model_performance_table.csv"
)

if (
  !file.exists(
    primary_performance_path
  )
) {
  stop(
    paste0(
      "Missing tables/publication_model_performance_table.csv. ",
      "Run corrected Script 07 first."
    ),
    call. = FALSE
  )
}

primary_performance <- readr::read_csv(
  primary_performance_path,
  show_col_types = FALSE
)

required_primary_cols <- c(
  "Model",
  "ROC-AUC",
  "PR-AUC",
  "Brier score"
)

missing_primary_cols <- setdiff(
  required_primary_cols,
  names(
    primary_performance
  )
)

if (
  length(
    missing_primary_cols
  ) > 0
) {
  stop(
    "Primary performance table missing columns: ",
    paste(
      missing_primary_cols,
      collapse = ", "
    ),
    call. = FALSE
  )
}

primary_core <- primary_performance %>%
  dplyr::transmute(
    Model = Model,
    Primary_ROC_AUC =
      `ROC-AUC`,
    Primary_PR_AUC =
      `PR-AUC`,
    Primary_Brier =
      `Brier score`
  )

complete_case_core <- complete_case_model_performance %>%
  dplyr::transmute(
    Model = Model,
    CompleteCase_ROC_AUC =
      ROC_AUC,
    CompleteCase_PR_AUC =
      PR_AUC,
    CompleteCase_Brier =
      Brier_Score
  )

primary_vs_complete_case <- primary_core %>%
  dplyr::inner_join(
    complete_case_core,
    by = "Model"
  ) %>%
  dplyr::mutate(
    Delta_ROC_AUC =
      CompleteCase_ROC_AUC -
      Primary_ROC_AUC,
    Delta_PR_AUC =
      CompleteCase_PR_AUC -
      Primary_PR_AUC,
    Delta_Brier =
      CompleteCase_Brier -
      Primary_Brier,
    Absolute_Delta_ROC_AUC =
      abs(
        Delta_ROC_AUC
      )
  ) %>%
  dplyr::arrange(
    dplyr::desc(
      Primary_ROC_AUC
    )
  )

cat(
  "\n============================================\n"
)

cat(
  "PRIMARY VS COMPLETE-CASE ANALYSIS\n"
)

cat(
  "============================================\n"
)

print(
  primary_vs_complete_case,
  width = Inf,
  n = Inf
)

readr::write_csv(
  primary_vs_complete_case,
  here::here(
    "tables",
    "primary_vs_complete_case_performance.csv"
  )
)


# ============================================================
# 32. MODEL RANK COMPARISON
# ============================================================

primary_rank <- primary_performance %>%
  dplyr::arrange(
    dplyr::desc(
      `ROC-AUC`
    )
  ) %>%
  dplyr::mutate(
    Primary_ROC_Rank =
      dplyr::row_number()
  ) %>%
  dplyr::select(
    Model,
    Primary_ROC_Rank
  )

complete_case_rank <- complete_case_model_performance %>%
  dplyr::arrange(
    dplyr::desc(
      ROC_AUC
    )
  ) %>%
  dplyr::mutate(
    CompleteCase_ROC_Rank =
      dplyr::row_number()
  ) %>%
  dplyr::select(
    Model,
    CompleteCase_ROC_Rank
  )

rank_comparison <- primary_rank %>%
  dplyr::inner_join(
    complete_case_rank,
    by = "Model"
  ) %>%
  dplyr::mutate(
    Rank_Change =
      CompleteCase_ROC_Rank -
      Primary_ROC_Rank
  )

readr::write_csv(
  rank_comparison,
  here::here(
    "tables",
    "primary_vs_complete_case_rank_comparison.csv"
  )
)


# ============================================================
# 33. SAVE FINAL COMPLETE-CASE MODELS
# ============================================================

complete_case_final_models <- list(
  Logistic = final_cc_logistic,
  RandomForest = final_cc_rf,
  DecisionTree = final_cc_tree,
  XGBoost = final_cc_xgb,
  SVM = final_cc_svm,
  NeuralNet = final_cc_nn,
  AdaBoost = final_cc_ada,
  NaiveBayes = final_cc_nb
)

saveRDS(
  complete_case_final_models,
  here::here(
    "artifacts",
    "complete_case_final_base_models.rds"
  )
)

complete_case_knn_components <- list(
  train_matrix =
    knn_cc_matrix$train,
  train_outcome =
    final_train_cc_scaled$CVD,
  k = 5,
  feature_names =
    colnames(
      knn_cc_matrix$train
    )
)

saveRDS(
  complete_case_knn_components,
  here::here(
    "artifacts",
    "complete_case_knn_components.rds"
  )
)

saveRDS(
  final_recipe_cc_unscaled,
  here::here(
    "artifacts",
    "complete_case_final_recipe_unscaled.rds"
  )
)

saveRDS(
  final_recipe_cc_scaled,
  here::here(
    "artifacts",
    "complete_case_final_recipe_scaled.rds"
  )
)


# ============================================================
# 34. SENSITIVITY ANALYSIS SUMMARY
# ============================================================

sensitivity_analysis_summary <- tibble::tibble(
  Metric = c(
    "Original training N",
    "Complete-case training N",
    "Training retained %",
    "Original independent test N",
    "Complete-case independent test N",
    "Test retained %",
    "Complete-case training CVD prevalence %",
    "Complete-case test CVD prevalence %",
    "Maximum absolute ROC-AUC change across models",
    "Logistic ROC-AUC change",
    "Stacked ROC-AUC change",
    "Stacked Brier-score change"
  ),
  Value = c(
    nrow(train_raw),
    nrow(train_cc),
    round(
      100 *
        nrow(train_cc) /
        nrow(train_raw),
      2
    ),
    nrow(test_raw),
    nrow(test_cc),
    round(
      100 *
        nrow(test_cc) /
        nrow(test_raw),
      2
    ),
    round(
      100 *
        mean(
          train_cc$CVD == "Yes"
        ),
      2
    ),
    round(
      100 *
        mean(
          test_cc$CVD == "Yes"
        ),
      2
    ),
    max(
      primary_vs_complete_case$
        Absolute_Delta_ROC_AUC,
      na.rm = TRUE
    ),
    primary_vs_complete_case %>%
      dplyr::filter(
        Model == "Logistic"
      ) %>%
      dplyr::pull(
        Delta_ROC_AUC
      ),
    primary_vs_complete_case %>%
      dplyr::filter(
        Model == "Stacked"
      ) %>%
      dplyr::pull(
        Delta_ROC_AUC
      ),
    primary_vs_complete_case %>%
      dplyr::filter(
        Model == "Stacked"
      ) %>%
      dplyr::pull(
        Delta_Brier
      )
  )
)

cat(
  "\n============================================\n"
)

cat(
  "COMPLETE-CASE SENSITIVITY SUMMARY\n"
)

cat(
  "============================================\n"
)

print(
  sensitivity_analysis_summary,
  width = Inf
)

readr::write_csv(
  sensitivity_analysis_summary,
  here::here(
    "tables",
    "complete_case_sensitivity_summary.csv"
  )
)


# ============================================================
# 35. HUMAN-READABLE REPORT
# ============================================================

report_path <- here::here(
  "logs",
  "complete_case_sensitivity_analysis_report.txt"
)

sink(
  report_path
)

cat(
  "COMPLETE-CASE SENSITIVITY ANALYSIS\n"
)

cat(
  "==================================\n\n"
)

cat(
  "Purpose:\n"
)

cat(
  paste0(
    "To determine whether the principal findings of the ",
    "primary analysis were materially dependent on the ",
    "missing-data imputation strategy.\n\n"
  )
)

cat(
  "Design safeguards:\n"
)

cat(
  "- Same frozen participant-level train/test split.\n"
)

cat(
  "- Same 13 predictors.\n"
)

cat(
  "- Complete cases defined before modelling.\n"
)

cat(
  "- No imputation performed.\n"
)

cat(
  "- Original fixed fold assignments preserved by RANDID.\n"
)

cat(
  "- SMOTENC applied only to analysis/training data.\n"
)

cat(
  "- Same model engines and hyperparameters as Scripts 05/06.\n"
)

cat(
  "- Scaling only for SVM, Neural Network and kNN.\n"
)

cat(
  "- Logistic stacking meta-learner trained only from OOF predictions.\n"
)

cat(
  "- Independent test subset used only for final evaluation.\n\n"
)

cat(
  "Retention:\n"
)

print(
  complete_case_retention
)

cat(
  "\nOutcome distribution:\n"
)

print(
  complete_case_outcome_distribution
)

cat(
  "\nFixed-fold audit:\n"
)

print(
  complete_case_fold_audit
)

cat(
  "\nRecipe step audit:\n"
)

print(
  complete_case_recipe_step_audit
)

cat(
  "\nFinal preprocessing audit:\n"
)

print(
  complete_case_final_preprocessing_audit
)

cat(
  "\nComplete-case independent-test performance:\n"
)

print(
  complete_case_model_performance
)

cat(
  "\nMCC audit:\n"
)

print(
  mcc_audit
)

cat(
  "\nPrimary versus complete-case performance:\n"
)

print(
  primary_vs_complete_case
)

cat(
  "\nModel rank comparison:\n"
)

print(
  rank_comparison
)

cat(
  "\nSensitivity-analysis summary:\n"
)

print(
  sensitivity_analysis_summary
)

sink()


# ============================================================
# 36. SAVE SESSION INFORMATION
# ============================================================

writeLines(
  capture.output(
    sessionInfo()
  ),
  here::here(
    "logs",
    "sessionInfo_script10.txt"
  )
)


# ============================================================
# 37. FINAL CONSOLE SUMMARY
# ============================================================

cat(
  "\n============================================\n"
)

cat(
  "SCRIPT 10 COMPLETE\n"
)

cat(
  "============================================\n\n"
)

cat(
  "Complete-case training participants: ",
  nrow(train_cc),
  "\n",
  sep = ""
)

cat(
  "Complete-case independent test participants: ",
  nrow(test_cc),
  "\n",
  sep = ""
)

cat(
  "Base models evaluated: 9\n"
)

cat(
  "Stacked model evaluated: 1\n"
)

cat(
  "Imputation performed: NO\n"
)

cat(
  "SMOTENC restricted to training/resampling data: YES\n"
)

cat(
  "Original fixed fold assignments preserved by RANDID: YES\n"
)

cat(
  "MCC calculated using double precision: YES\n"
)

cat(
  "Primary analysis artifacts overwritten: NO\n"
)

cat(
  "Existing Shiny deployment modified: NO\n\n"
)

cat(
  "Key outputs:\n",
  "  tables/complete_case_retention.csv\n",
  "  tables/complete_case_outcome_distribution.csv\n",
  "  tables/complete_case_fixed_fold_audit.csv\n",
  "  tables/complete_case_recipe_step_audit.csv\n",
  "  tables/complete_case_final_preprocessing_audit.csv\n",
  "  tables/complete_case_model_performance.csv\n",
  "  tables/complete_case_mcc_audit.csv\n",
  "  tables/primary_vs_complete_case_performance.csv\n",
  "  tables/primary_vs_complete_case_rank_comparison.csv\n",
  "  tables/complete_case_sensitivity_summary.csv\n\n",
  sep = ""
)

cat(
  "Complete-case sensitivity analysis is ready for review.\n"
)
