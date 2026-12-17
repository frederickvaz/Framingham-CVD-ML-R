# ============================================================
# 04_preprocessing_and_resampling_framework.R
# Framingham CVD ML Study - Peer Review Revision
#
# Purpose:
#   1. Load the frozen training and test partitions
#   2. Create ONE fixed stratified 5-fold CV structure
#   3. Define leakage-safe preprocessing rules
#   4. Define fold-specific imputation strategy
#   5. Define algorithm-specific scaling strategy
#   6. Specify SMOTENC for mixed numeric/categorical predictors
#   7. Audit fold balance and participant separation
#   8. Save all resampling infrastructure for later model fitting
#
# IMPORTANT:
#   - This script DOES NOT train the nine ML models
#   - This script DOES NOT modify the frozen test set
#   - This script DOES NOT create one global SMOTENC dataset
#   - SMOTENC will be applied separately inside each analysis fold
#     during model training in Script 05
# ============================================================


# ------------------------------------------------------------
# 0. SETUP
# ------------------------------------------------------------

required_packages <- c(
  "here",
  "dplyr",
  "readr",
  "tibble",
  "caret",
  "recipes",
  "themis",
  "purrr"
)

missing_packages <- required_packages[
  !sapply(required_packages, requireNamespace, quietly = TRUE)
]

if (length(missing_packages) > 0) {
  install.packages(missing_packages)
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
cat("PREPROCESSING & RESAMPLING FRAMEWORK\n")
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
# 2. LOAD FROZEN TRAIN / TEST DATASETS
# ------------------------------------------------------------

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
    "Missing frozen training dataset. ",
    "Run Script 03 first.",
    call. = FALSE
  )
}

if (!file.exists(test_path)) {
  stop(
    "Missing frozen test dataset. ",
    "Run Script 03 first.",
    call. = FALSE
  )
}

train_raw <- readRDS(train_path)
test_raw  <- readRDS(test_path)

cat(
  "Frozen training N: ",
  nrow(train_raw),
  "\n",
  sep = ""
)

cat(
  "Frozen testing N: ",
  nrow(test_raw),
  "\n\n",
  sep = ""
)


# ------------------------------------------------------------
# 3. DEFINE VARIABLE ROLES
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
    "Training dataset missing: ",
    paste(
      missing_train_vars,
      collapse = ", "
    ),
    call. = FALSE
  )
}

if (length(missing_test_vars) > 0) {
  stop(
    "Testing dataset missing: ",
    paste(
      missing_test_vars,
      collapse = ", "
    ),
    call. = FALSE
  )
}


# ------------------------------------------------------------
# 4. CONFIRM TEST SET REMAINS ISOLATED
# ------------------------------------------------------------

participant_overlap <- intersect(
  train_raw$RANDID,
  test_raw$RANDID
)

if (length(participant_overlap) > 0) {
  stop(
    "Participant overlap detected between ",
    "training and testing sets.",
    call. = FALSE
  )
}

cat(
  "Train/test participant overlap: 0\n\n"
)


# ------------------------------------------------------------
# 5. CONFIRM OUTCOME LEVELS
# ------------------------------------------------------------

train_raw$CVD <- factor(
  train_raw$CVD,
  levels = c("No", "Yes")
)

test_raw$CVD <- factor(
  test_raw$CVD,
  levels = c("No", "Yes")
)

if (anyNA(train_raw$CVD)) {
  stop(
    "Unexpected outcome coding in training data.",
    call. = FALSE
  )
}

if (anyNA(test_raw$CVD)) {
  stop(
    "Unexpected outcome coding in test data.",
    call. = FALSE
  )
}


# ------------------------------------------------------------
# 6. CREATE FIXED STRATIFIED 5-FOLD CV
# ------------------------------------------------------------
#
# createFolds() returns assessment/validation indices.
# The complement becomes the analysis/training portion.
#
# These exact folds will be used by ALL nine models.

set.seed(42)

cv_folds <- caret::createFolds(
  train_raw$CVD,
  k = 5,
  list = TRUE,
  returnTrain = FALSE
)

cat(
  "Fixed stratified 5-fold CV created.\n\n"
)


# ------------------------------------------------------------
# 7. CREATE PARTICIPANT-LEVEL FOLD ASSIGNMENT TABLE
# ------------------------------------------------------------

fold_assignment <- tibble::tibble(
  RANDID = train_raw$RANDID,
  CVD = train_raw$CVD,
  fold = NA_integer_
)

for (k in seq_along(cv_folds)) {
  
  fold_assignment$fold[
    cv_folds[[k]]
  ] <- k
}

if (anyNA(fold_assignment$fold)) {
  stop(
    "Some training participants were not assigned ",
    "to a CV fold.",
    call. = FALSE
  )
}

if (anyDuplicated(fold_assignment$RANDID)) {
  stop(
    "Duplicate RANDID detected in fold assignment.",
    call. = FALSE
  )
}

readr::write_csv(
  fold_assignment,
  here::here(
    "tables",
    "cv5_fold_assignment.csv"
  )
)


# ------------------------------------------------------------
# 8. AUDIT FOLD SAMPLE SIZES AND CLASS BALANCE
# ------------------------------------------------------------

fold_summary <- fold_assignment %>%
  dplyr::group_by(fold) %>%
  dplyr::summarise(
    assessment_n = dplyr::n(),
    
    CVD_No = sum(
      CVD == "No"
    ),
    
    CVD_Yes = sum(
      CVD == "Yes"
    ),
    
    CVD_Prevalence_pct = round(
      100 *
        mean(
          CVD == "Yes"
        ),
      2
    ),
    
    .groups = "drop"
  )

cat(
  "============================================\n"
)

cat(
  "ASSESSMENT FOLD SUMMARY\n"
)

cat(
  "============================================\n"
)

print(
  fold_summary,
  width = Inf
)

readr::write_csv(
  fold_summary,
  here::here(
    "tables",
    "cv5_fold_summary.csv"
  )
)


# ------------------------------------------------------------
# 9. ANALYSIS / ASSESSMENT COUNTS FOR EACH FOLD
# ------------------------------------------------------------

fold_analysis_summary <- purrr::map_dfr(
  seq_along(cv_folds),
  function(k) {
    
    assessment_idx <- cv_folds[[k]]
    
    analysis_idx <- setdiff(
      seq_len(
        nrow(train_raw)
      ),
      assessment_idx
    )
    
    analysis_data <- train_raw[
      analysis_idx,
      ,
      drop = FALSE
    ]
    
    assessment_data <- train_raw[
      assessment_idx,
      ,
      drop = FALSE
    ]
    
    tibble::tibble(
      fold = k,
      
      analysis_n =
        nrow(analysis_data),
      
      analysis_CVD_No =
        sum(
          analysis_data$CVD == "No"
        ),
      
      analysis_CVD_Yes =
        sum(
          analysis_data$CVD == "Yes"
        ),
      
      analysis_prevalence_pct =
        round(
          100 *
            mean(
              analysis_data$CVD == "Yes"
            ),
          2
        ),
      
      assessment_n =
        nrow(assessment_data),
      
      assessment_CVD_No =
        sum(
          assessment_data$CVD == "No"
        ),
      
      assessment_CVD_Yes =
        sum(
          assessment_data$CVD == "Yes"
        ),
      
      assessment_prevalence_pct =
        round(
          100 *
            mean(
              assessment_data$CVD == "Yes"
            ),
          2
        )
    )
  }
)

cat(
  "\n============================================\n"
)

cat(
  "ANALYSIS / ASSESSMENT DISTRIBUTION\n"
)

cat(
  "============================================\n"
)

print(
  fold_analysis_summary,
  width = Inf
)

readr::write_csv(
  fold_analysis_summary,
  here::here(
    "tables",
    "cv5_analysis_assessment_summary.csv"
  )
)


# ------------------------------------------------------------
# 10. CHECK CV ASSESSMENT COVERAGE
# ------------------------------------------------------------

all_assessment_indices <- unlist(
  cv_folds,
  use.names = FALSE
)

coverage_check <- tibble::tibble(
  metric = c(
    "Training participants",
    "Total assessment appearances",
    "Unique assessment participants",
    "Participants appearing >1 time in assessment",
    "Participants never appearing in assessment"
  ),
  
  value = c(
    nrow(train_raw),
    
    length(
      all_assessment_indices
    ),
    
    length(
      unique(
        all_assessment_indices
      )
    ),
    
    sum(
      duplicated(
        all_assessment_indices
      )
    ),
    
    nrow(train_raw) -
      length(
        unique(
          all_assessment_indices
        )
      )
  )
)

cat(
  "\n============================================\n"
)

cat(
  "OOF COVERAGE CHECK\n"
)

cat(
  "============================================\n"
)

print(
  coverage_check
)

readr::write_csv(
  coverage_check,
  here::here(
    "tables",
    "cv5_oof_coverage_check.csv"
  )
)


# ------------------------------------------------------------
# 11. CHECK PARTICIPANT SEPARATION WITHIN EACH FOLD
# ------------------------------------------------------------

fold_leakage_check <- purrr::map_dfr(
  seq_along(cv_folds),
  function(k) {
    
    assessment_idx <- cv_folds[[k]]
    
    analysis_idx <- setdiff(
      seq_len(
        nrow(train_raw)
      ),
      assessment_idx
    )
    
    analysis_ids <- train_raw$RANDID[
      analysis_idx
    ]
    
    assessment_ids <- train_raw$RANDID[
      assessment_idx
    ]
    
    overlap <- intersect(
      analysis_ids,
      assessment_ids
    )
    
    tibble::tibble(
      fold = k,
      analysis_n = length(
        analysis_ids
      ),
      assessment_n = length(
        assessment_ids
      ),
      participant_overlap_n =
        length(
          overlap
        )
    )
  }
)

cat(
  "\nParticipant overlap within folds:\n"
)

print(
  fold_leakage_check
)

if (
  any(
    fold_leakage_check$
    participant_overlap_n > 0
  )
) {
  
  stop(
    "Participant leakage detected in CV folds.",
    call. = FALSE
  )
}

readr::write_csv(
  fold_leakage_check,
  here::here(
    "tables",
    "cv5_fold_leakage_check.csv"
  )
)


# ------------------------------------------------------------
# 12. DEFINE IMPUTATION STRATEGY
# ------------------------------------------------------------
#
# PRIMARY REVISION STRATEGY:
#
# Continuous variables:
#   Median imputation
#
# Categorical variables:
#   Mode imputation
#
# IMPORTANT:
#   Recipe parameters must be estimated from the
#   ANALYSIS portion of each fold only.
#
# This script defines the recipe blueprint.
# It does NOT prep() the recipe globally.

base_recipe_template <- recipes::recipe(
  CVD ~ .,
  data = train_raw %>%
    dplyr::select(
      -RANDID
    )
) %>%
  
  # Median imputation for continuous predictors
  recipes::step_impute_median(
    recipes::all_numeric_predictors()
  ) %>%
  
  # Mode imputation for nominal predictors
  recipes::step_impute_mode(
    recipes::all_nominal_predictors()
  )


# ------------------------------------------------------------
# 13. DEFINE SMOTENC RECIPE TEMPLATE
# ------------------------------------------------------------
#
# Because predictors contain both continuous and categorical
# variables, SMOTENC is more appropriate than ordinary SMOTE.
#
# SMOTENC must be applied to the ANALYSIS/TRAINING portion
# of a fold only.
#
# skip = TRUE means synthetic observations are created during
# training preparation but NOT when baking assessment/test data.

smotenc_recipe_template <- base_recipe_template %>%
  
  themis::step_smotenc(
    CVD,
    over_ratio = 1,
    neighbors = 5,
    skip = TRUE,
    seed = 42
  )


# ------------------------------------------------------------
# 14. DEFINE NORMALIZED RECIPE TEMPLATE
# ------------------------------------------------------------
#
# For scale-sensitive models:
#   SVM
#   Neural Network
#   kNN
#
# Logistic Regression will remain unscaled in the primary
# analysis to retain conventional coefficient interpretation.
#
# Tree-based models do not require normalization.
#
# For the scale-sensitive pipeline, normalize continuous
# predictors using parameters learned from the analysis fold.
#
# SMOTENC occurs first because it is specifically designed for
# mixed numeric/categorical predictors and uses Gower distance.

scaled_smotenc_recipe_template <-
  smotenc_recipe_template %>%
  
  recipes::step_normalize(
    recipes::all_numeric_predictors()
  )


# ------------------------------------------------------------
# 15. PREPROCESSING STRATEGY TABLE
# ------------------------------------------------------------

preprocessing_strategy <- tibble::tribble(
  
  ~Component,
  ~Primary_strategy,
  ~Where_parameters_are_learned,
  
  "Continuous missing values",
  "Median imputation",
  "Analysis fold only; full training set for final model",
  
  "Categorical missing values",
  "Mode imputation",
  "Analysis fold only; full training set for final model",
  
  "Class imbalance",
  "SMOTENC; target minority/majority ratio = 1; 5 neighbours",
  "Analysis fold only; never assessment or test",
  
  "Scaling",
  "Mean-zero / SD-one normalization for scale-sensitive algorithms",
  "Analysis fold only; full training set for final model",
  
  "Cross-validation",
  "Fixed stratified 5-fold CV",
  "Training set only",
  
  "Meta-learner input",
  "Out-of-fold probabilities from nine base models",
  "Training set only",
  
  "Independent test evaluation",
  "Frozen 30% participant-level test set",
  "Used only after modelling choices are finalized",
  
  "Threshold optimization",
  "To be derived from training OOF probabilities",
  "Training set only"
)

readr::write_csv(
  preprocessing_strategy,
  here::here(
    "tables",
    "preprocessing_strategy.csv"
  )
)


# ------------------------------------------------------------
# 16. ALGORITHM-SPECIFIC PREPROCESSING PLAN
# ------------------------------------------------------------

algorithm_preprocessing <- tibble::tribble(
  
  ~Model,
  ~Imputation,
  ~SMOTENC,
  ~Normalization,
  ~Reason,
  
  "Logistic Regression",
  "Yes",
  "Yes",
  "No",
  "Scaling not required for predictive fitting; retains conventional coefficient interpretation",
  
  "Random Forest",
  "Yes",
  "Yes",
  "No",
  "Tree-based model; scale invariant",
  
  "Decision Tree",
  "Yes",
  "Yes",
  "No",
  "Tree-based model; scale invariant",
  
  "XGBoost",
  "Yes",
  "Yes",
  "No",
  "Tree-based boosting; normalization unnecessary",
  
  "Support Vector Machine",
  "Yes",
  "Yes",
  "Yes",
  "Distance/margin based and scale sensitive",
  
  "Neural Network",
  "Yes",
  "Yes",
  "Yes",
  "Optimization benefits from comparable predictor scales",
  
  "k-Nearest Neighbours",
  "Yes",
  "Yes",
  "Yes",
  "Distance based and strongly scale sensitive",
  
  "AdaBoost",
  "Yes",
  "Yes",
  "No",
  "Tree-based weak learners in current implementation",
  
  "Naive Bayes",
  "Yes",
  "Yes",
  "No",
  "Normalization not required for primary implementation"
)

readr::write_csv(
  algorithm_preprocessing,
  here::here(
    "tables",
    "algorithm_preprocessing_plan.csv"
  )
)


# ------------------------------------------------------------
# 17. DEMONSTRATE ONE-FOLD RECIPE SAFETY
# ------------------------------------------------------------
#
# This is an AUDIT ONLY.
#
# We prepare the recipe using Fold 1 analysis data and then
# bake Fold 1 assessment data.
#
# This verifies that:
#   1. Missingness is handled
#   2. SMOTENC creates synthetic examples only in training
#   3. Assessment observations are NOT oversampled
#
# No model is trained.

audit_fold <- 1

audit_assessment_idx <- cv_folds[[audit_fold]]

audit_analysis_idx <- setdiff(
  seq_len(
    nrow(train_raw)
  ),
  audit_assessment_idx
)

audit_analysis <- train_raw[
  audit_analysis_idx,
  ,
  drop = FALSE
] %>%
  dplyr::select(
    -RANDID
  )

audit_assessment <- train_raw[
  audit_assessment_idx,
  ,
  drop = FALSE
] %>%
  dplyr::select(
    -RANDID
  )


# ------------------------------------------------------------
# 18. PREP SMOTENC RECIPE USING ANALYSIS FOLD ONLY
# ------------------------------------------------------------

set.seed(42)

audit_recipe_prepped <- recipes::prep(
  smotenc_recipe_template,
  training = audit_analysis,
  retain = TRUE
)


# ------------------------------------------------------------
# 19. JUICE ANALYSIS DATA
# ------------------------------------------------------------
#
# juice() returns the training data after preprocessing,
# including SMOTENC-generated observations.

audit_analysis_processed <-
  recipes::juice(
    audit_recipe_prepped
  )


# ------------------------------------------------------------
# 20. BAKE ASSESSMENT DATA
# ------------------------------------------------------------
#
# Because step_smotenc(skip = TRUE), assessment rows
# are not synthetically oversampled.

audit_assessment_processed <-
  recipes::bake(
    audit_recipe_prepped,
    new_data = audit_assessment
  )


# ------------------------------------------------------------
# 21. AUDIT SMOTENC BEHAVIOUR
# ------------------------------------------------------------

audit_preprocessing_summary <- tibble::tibble(
  
  metric = c(
    "Original analysis-fold rows",
    "Processed analysis-fold rows after SMOTENC",
    "Original assessment-fold rows",
    "Processed assessment-fold rows",
    "Missing predictor values in processed analysis data",
    "Missing predictor values in processed assessment data"
  ),
  
  value = c(
    nrow(
      audit_analysis
    ),
    
    nrow(
      audit_analysis_processed
    ),
    
    nrow(
      audit_assessment
    ),
    
    nrow(
      audit_assessment_processed
    ),
    
    sum(
      is.na(
        audit_analysis_processed[
          final_predictors
        ]
      )
    ),
    
    sum(
      is.na(
        audit_assessment_processed[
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
  "FOLD-1 PREPROCESSING AUDIT\n"
)

cat(
  "============================================\n"
)

print(
  audit_preprocessing_summary
)

readr::write_csv(
  audit_preprocessing_summary,
  here::here(
    "tables",
    "fold1_preprocessing_audit.csv"
  )
)


# ------------------------------------------------------------
# 22. AUDIT CLASS BALANCE BEFORE / AFTER SMOTENC
# ------------------------------------------------------------

audit_class_balance <- dplyr::bind_rows(
  
  tibble::tibble(
    Dataset =
      "Analysis before SMOTENC",
    
    No = sum(
      audit_analysis$CVD == "No"
    ),
    
    Yes = sum(
      audit_analysis$CVD == "Yes"
    )
  ),
  
  tibble::tibble(
    Dataset =
      "Analysis after SMOTENC",
    
    No = sum(
      audit_analysis_processed$CVD == "No"
    ),
    
    Yes = sum(
      audit_analysis_processed$CVD == "Yes"
    )
  ),
  
  tibble::tibble(
    Dataset =
      "Assessment after bake",
    
    No = sum(
      audit_assessment_processed$CVD == "No"
    ),
    
    Yes = sum(
      audit_assessment_processed$CVD == "Yes"
    )
  )
) %>%
  
  dplyr::mutate(
    CVD_Prevalence_pct =
      round(
        100 *
          Yes /
          (
            No + Yes
          ),
        2
      )
  )

cat(
  "\nFold-1 class balance audit:\n"
)

print(
  audit_class_balance
)

readr::write_csv(
  audit_class_balance,
  here::here(
    "tables",
    "fold1_smotenc_class_balance.csv"
  )
)


# ------------------------------------------------------------
# 23. CRITICAL ASSESSMENT-SIZE CHECK
# ------------------------------------------------------------

if (
  nrow(
    audit_assessment_processed
  ) !=
  nrow(
    audit_assessment
  )
) {
  
  stop(
    "Assessment fold size changed after preprocessing. ",
    "SMOTENC must not be applied to assessment data.",
    call. = FALSE
  )
}

cat(
  "\nAssessment fold remained unchanged in size after baking: YES\n"
)


# ------------------------------------------------------------
# 24. SAVE FOLD INDICES
# ------------------------------------------------------------

saveRDS(
  cv_folds,
  here::here(
    "artifacts",
    "cv5_assessment_indices.rds"
  )
)


# ------------------------------------------------------------
# 25. SAVE RESAMPLING SPECIFICATION
# ------------------------------------------------------------

resampling_spec <- list(
  
  random_seed = 42,
  
  number_of_folds = 5,
  
  fold_type =
    "Stratified 5-fold cross-validation",
  
  assessment_indices =
    cv_folds,
  
  training_n =
    nrow(
      train_raw
    ),
  
  outcome =
    outcome_var,
  
  participant_id =
    id_var,
  
  continuous_predictors =
    continuous_vars,
  
  categorical_predictors =
    categorical_vars,
  
  final_predictors =
    final_predictors,
  
  continuous_imputation =
    "Median",
  
  categorical_imputation =
    "Mode",
  
  imbalance_method =
    "SMOTENC",
  
  smotenc_neighbors =
    5,
  
  smotenc_over_ratio =
    1,
  
  normalized_models = c(
    "Support Vector Machine",
    "Neural Network",
    "k-Nearest Neighbours"
  ),
  
  unnormalized_models = c(
    "Logistic Regression",
    "Random Forest",
    "Decision Tree",
    "XGBoost",
    "AdaBoost",
    "Naive Bayes"
  ),
  
  test_set_policy =
    paste(
      "Frozen independent test set.",
      "No test-set information may be used",
      "for imputation, scaling, SMOTENC,",
      "model fitting, stacking or threshold optimization."
    )
)

saveRDS(
  resampling_spec,
  here::here(
    "artifacts",
    "resampling_preprocessing_spec.rds"
  )
)


# ------------------------------------------------------------
# 26. SAVE RECIPE TEMPLATES
# ------------------------------------------------------------

saveRDS(
  base_recipe_template,
  here::here(
    "artifacts",
    "recipe_template_imputation_only.rds"
  )
)

saveRDS(
  smotenc_recipe_template,
  here::here(
    "artifacts",
    "recipe_template_smotenc.rds"
  )
)

saveRDS(
  scaled_smotenc_recipe_template,
  here::here(
    "artifacts",
    "recipe_template_scaled_smotenc.rds"
  )
)


# ------------------------------------------------------------
# 27. SAVE SESSION / PACKAGE INFORMATION
# ------------------------------------------------------------

session_info_text <- capture.output(
  sessionInfo()
)

writeLines(
  session_info_text,
  here::here(
    "logs",
    "sessionInfo_script04.txt"
  )
)


# ------------------------------------------------------------
# 28. WRITE HUMAN-READABLE REPORT
# ------------------------------------------------------------

report_path <- here::here(
  "logs",
  "preprocessing_resampling_framework_report.txt"
)

sink(
  report_path
)

cat(
  "PREPROCESSING AND RESAMPLING FRAMEWORK\n"
)

cat(
  "======================================\n\n"
)

cat(
  "Frozen training sample: ",
  nrow(train_raw),
  "\n",
  sep = ""
)

cat(
  "Frozen test sample: ",
  nrow(test_raw),
  "\n",
  sep = ""
)

cat(
  "Train/test RANDID overlap: ",
  length(
    participant_overlap
  ),
  "\n\n",
  sep = ""
)

cat(
  "Cross-validation:\n",
  "Fixed stratified 5-fold CV using training participants only.\n\n"
)

cat(
  "Assessment-fold summary:\n"
)

print(
  fold_summary
)

cat(
  "\nAnalysis/assessment summary:\n"
)

print(
  fold_analysis_summary
)

cat(
  "\nOOF coverage check:\n"
)

print(
  coverage_check
)

cat(
  "\nParticipant leakage check:\n"
)

print(
  fold_leakage_check
)

cat(
  "\nPreprocessing strategy:\n"
)

print(
  preprocessing_strategy
)

cat(
  "\nAlgorithm-specific preprocessing:\n"
)

print(
  algorithm_preprocessing
)

cat(
  "\nFold-1 preprocessing audit:\n"
)

print(
  audit_preprocessing_summary
)

cat(
  "\nFold-1 SMOTENC class balance:\n"
)

print(
  audit_class_balance
)

sink()


# ------------------------------------------------------------
# 29. FINAL CONSOLE SUMMARY
# ------------------------------------------------------------

cat(
  "\n============================================\n"
)

cat(
  "PREPROCESSING FRAMEWORK COMPLETE\n"
)

cat(
  "============================================\n\n"
)

cat(
  "Training participants: ",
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
  "CV folds: 5\n"
)

cat(
  "Fold stratification: CVD\n"
)

cat(
  "Imputation: median continuous / mode categorical\n"
)

cat(
  "Class balancing: fold-specific SMOTENC\n"
)

cat(
  "SMOTENC neighbours: 5\n"
)

cat(
  "SMOTENC target ratio: 1\n"
)

cat(
  "Normalization: SVM, Neural Network and kNN only\n\n"
)

cat(
  "Saved infrastructure:\n",
  "  artifacts/cv5_assessment_indices.rds\n",
  "  artifacts/resampling_preprocessing_spec.rds\n",
  "  artifacts/recipe_template_imputation_only.rds\n",
  "  artifacts/recipe_template_smotenc.rds\n",
  "  artifacts/recipe_template_scaled_smotenc.rds\n\n",
  sep = ""
)

cat(
  "No predictive model has been fitted in this script.\n",
  "The frozen test set remains untouched.\n"
)