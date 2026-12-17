# ============================================================
# 05_base_model_training_and_oof.R
# Framingham CVD ML Study - Peer Review Revision
#
# Purpose:
#   1. Load frozen training data and fixed 5-fold CV structure
#   2. Apply leakage-safe fold-specific preprocessing
#   3. Apply SMOTENC ONLY within each analysis fold
#   4. Fit nine prespecified base models
#   5. Generate one out-of-fold (OOF) probability per participant
#      from each model
#   6. Validate OOF completeness and probability ranges
#   7. Save the OOF prediction matrix for later stacking
#
# Nine base models:
#   1. Logistic Regression
#   2. Random Forest
#   3. Decision Tree
#   4. XGBoost
#   5. Support Vector Machine
#   6. Neural Network
#   7. k-Nearest Neighbours
#   8. AdaBoost
#   9. Naive Bayes
#
# IMPORTANT:
#   - No stacking meta-learner is fitted here
#   - No threshold optimization is performed here
#   - No independent test-set evaluation is performed here
#   - The frozen test set remains untouched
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
  "pROC",
  "randomForest",
  "rpart",
  "xgboost",
  "e1071",
  "nnet",
  "class",
  "ada"
)

missing_packages <- required_packages[
  !sapply(required_packages, requireNamespace, quietly = TRUE)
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
cat("BASE MODEL TRAINING & OOF PREDICTIONS\n")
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
# 2. LOAD FROZEN TRAINING DATA
# ------------------------------------------------------------

train_path <- here::here(
  "artifacts",
  "train_raw_frozen.rds"
)

if (!file.exists(train_path)) {
  stop(
    "Missing artifacts/train_raw_frozen.rds. ",
    "Run Script 03 first.",
    call. = FALSE
  )
}

train_raw <- readRDS(train_path)

cat(
  "Frozen training participants: ",
  nrow(train_raw),
  "\n",
  sep = ""
)


# ------------------------------------------------------------
# 3. LOAD FIXED CV FOLDS
# ------------------------------------------------------------

fold_path <- here::here(
  "artifacts",
  "cv5_assessment_indices.rds"
)

if (!file.exists(fold_path)) {
  stop(
    "Missing artifacts/cv5_assessment_indices.rds. ",
    "Run Script 04 first.",
    call. = FALSE
  )
}

cv_folds <- readRDS(fold_path)

if (length(cv_folds) != 5) {
  stop(
    "Expected exactly 5 CV folds.",
    call. = FALSE
  )
}

cat(
  "Fixed CV folds loaded: ",
  length(cv_folds),
  "\n\n",
  sep = ""
)


# ------------------------------------------------------------
# 4. LOAD PREPROCESSING SPECIFICATION
# ------------------------------------------------------------

spec_path <- here::here(
  "artifacts",
  "resampling_preprocessing_spec.rds"
)

if (!file.exists(spec_path)) {
  stop(
    "Missing resampling_preprocessing_spec.rds. ",
    "Run Script 04 first.",
    call. = FALSE
  )
}

resampling_spec <- readRDS(spec_path)


# ------------------------------------------------------------
# 5. LOAD RECIPE TEMPLATES
# ------------------------------------------------------------

recipe_smotenc_path <- here::here(
  "artifacts",
  "recipe_template_smotenc.rds"
)

recipe_scaled_path <- here::here(
  "artifacts",
  "recipe_template_scaled_smotenc.rds"
)

if (!file.exists(recipe_smotenc_path) ||
    !file.exists(recipe_scaled_path)) {
  
  stop(
    "Preprocessing recipe templates are missing. ",
    "Run Script 04 first.",
    call. = FALSE
  )
}

recipe_smotenc_template <- readRDS(
  recipe_smotenc_path
)

recipe_scaled_template <- readRDS(
  recipe_scaled_path
)


# ------------------------------------------------------------
# 6. VARIABLE DEFINITIONS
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


# ------------------------------------------------------------
# 7. CONFIRM TRAINING DATA STRUCTURE
# ------------------------------------------------------------

required_vars <- c(
  id_var,
  final_predictors,
  outcome_var
)

missing_vars <- setdiff(
  required_vars,
  names(train_raw)
)

if (length(missing_vars) > 0) {
  stop(
    "Training data missing variables: ",
    paste(missing_vars, collapse = ", "),
    call. = FALSE
  )
}

train_raw$CVD <- factor(
  train_raw$CVD,
  levels = c("No", "Yes")
)

if (anyNA(train_raw$CVD)) {
  stop(
    "Unexpected CVD coding in frozen training data.",
    call. = FALSE
  )
}

if (anyDuplicated(train_raw$RANDID)) {
  stop(
    "Duplicate RANDID detected in frozen training data.",
    call. = FALSE
  )
}


# ------------------------------------------------------------
# 8. HELPER: ALIGN MODEL MATRIX COLUMNS
# ------------------------------------------------------------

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
  
  if (length(missing_in_new) > 0) {
    
    missing_matrix <- matrix(
      0,
      nrow = nrow(new_x),
      ncol = length(missing_in_new)
    )
    
    colnames(missing_matrix) <-
      missing_in_new
    
    new_x <- cbind(
      new_x,
      missing_matrix
    )
  }
  
  extra_in_new <- setdiff(
    colnames(new_x),
    colnames(train_x)
  )
  
  if (length(extra_in_new) > 0) {
    new_x <- new_x[
      ,
      !colnames(new_x) %in% extra_in_new,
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


# ------------------------------------------------------------
# 9. HELPER: EXTRACT POSITIVE CLASS PROBABILITY
# ------------------------------------------------------------

extract_yes_probability <- function(
    pred_object
) {
  
  # Numeric vector
  if (is.numeric(pred_object) &&
      is.null(dim(pred_object))) {
    
    return(
      as.numeric(pred_object)
    )
  }
  
  # Matrix / data frame
  if (
    is.matrix(pred_object) ||
    is.data.frame(pred_object)
  ) {
    
    pred_object <- as.matrix(
      pred_object
    )
    
    if (
      !is.null(
        colnames(pred_object)
      ) &&
      "Yes" %in%
      colnames(pred_object)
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
    
    if (ncol(pred_object) == 2) {
      
      return(
        as.numeric(
          pred_object[
            ,
            2
          ]
        )
      )
    }
    
    if (ncol(pred_object) == 1) {
      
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


# ------------------------------------------------------------
# 10. HELPER: PROBABILITY VALIDATION
# ------------------------------------------------------------

validate_probability <- function(
    p,
    expected_n,
    model_name,
    fold
) {
  
  if (length(p) != expected_n) {
    stop(
      paste0(
        model_name,
        " Fold ",
        fold,
        ": probability length = ",
        length(p),
        ", expected = ",
        expected_n
      ),
      call. = FALSE
    )
  }
  
  if (anyNA(p)) {
    stop(
      model_name,
      " Fold ",
      fold,
      ": NA probabilities detected.",
      call. = FALSE
    )
  }
  
  if (any(!is.finite(p))) {
    stop(
      model_name,
      " Fold ",
      fold,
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
      " Fold ",
      fold,
      ": probabilities outside [0,1].",
      call. = FALSE
    )
  }
  
  # protect against tiny floating point excursions
  p <- pmin(
    pmax(
      as.numeric(p),
      0
    ),
    1
  )
  
  p
}


# ------------------------------------------------------------
# 11. INITIALISE OOF PREDICTION MATRIX
# ------------------------------------------------------------

oof_predictions <- tibble::tibble(
  RANDID = train_raw$RANDID,
  CVD = train_raw$CVD,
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


# ------------------------------------------------------------
# 12. MODEL HYPERPARAMETERS
# ------------------------------------------------------------
#
# Prespecified rather than exhaustively tuned.
#
# This keeps the revision manageable and permits transparent
# reproduction of the comparative benchmark.

rf_mtry <- floor(
  sqrt(
    length(final_predictors)
  )
)

model_hyperparameters <- tibble::tribble(
  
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
  as.character(rf_mtry),
  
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
  model_hyperparameters,
  here::here(
    "tables",
    "base_model_hyperparameters.csv"
  )
)


# ------------------------------------------------------------
# 13. FOLD-LEVEL DIAGNOSTIC STORAGE
# ------------------------------------------------------------

fold_diagnostics <- list()

fold_auc_list <- list()


# ============================================================
# 14. FIVE-FOLD OOF LOOP
# ============================================================

for (k in seq_along(cv_folds)) {
  
  cat(
    "\n--------------------------------------------\n"
  )
  
  cat(
    "Processing Fold ",
    k,
    " of 5\n",
    sep = ""
  )
  
  cat(
    "--------------------------------------------\n"
  )
  
  
  # ----------------------------------------------------------
  # 14A. ANALYSIS / ASSESSMENT INDICES
  # ----------------------------------------------------------
  
  assessment_idx <- cv_folds[[k]]
  
  analysis_idx <- setdiff(
    seq_len(
      nrow(train_raw)
    ),
    assessment_idx
  )
  
  
  analysis_raw <- train_raw[
    analysis_idx,
    ,
    drop = FALSE
  ]
  
  assessment_raw <- train_raw[
    assessment_idx,
    ,
    drop = FALSE
  ]
  
  
  # ----------------------------------------------------------
  # 14B. PARTICIPANT LEAKAGE CHECK
  # ----------------------------------------------------------
  
  overlap_ids <- intersect(
    analysis_raw$RANDID,
    assessment_raw$RANDID
  )
  
  if (length(overlap_ids) > 0) {
    stop(
      "Participant leakage detected in Fold ",
      k,
      call. = FALSE
    )
  }
  
  
  # ----------------------------------------------------------
  # 14C. REMOVE RANDID BEFORE PREPROCESSING
  # ----------------------------------------------------------
  
  analysis_model <- analysis_raw %>%
    dplyr::select(
      -RANDID
    )
  
  assessment_model <- assessment_raw %>%
    dplyr::select(
      -RANDID
    )
  
  
  # ----------------------------------------------------------
  # 14D. UNNORMALIZED PREPROCESSING
  # ----------------------------------------------------------
  #
  # Median/mode imputation
  # +
  # SMOTENC on analysis data only
  
  set.seed(
    1000 + k
  )
  
  recipe_unscaled <- recipes::prep(
    recipe_smotenc_template,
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
  # 14E. NORMALIZED PREPROCESSING
  # ----------------------------------------------------------
  #
  # Used for SVM, Neural Network and kNN.
  
  set.seed(
    1000 + k
  )
  
  recipe_scaled <- recipes::prep(
    recipe_scaled_template,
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
  # 14F. PREPROCESSING CHECKS
  # ----------------------------------------------------------
  
  if (
    nrow(assess_unscaled) !=
    nrow(assessment_raw)
  ) {
    
    stop(
      "Assessment size changed in Fold ",
      k,
      call. = FALSE
    )
  }
  
  if (
    nrow(assess_scaled) !=
    nrow(assessment_raw)
  ) {
    
    stop(
      "Scaled assessment size changed in Fold ",
      k,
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
      "Missing values remain after unscaled preprocessing ",
      "in Fold ",
      k,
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
      "Missing values remain after scaled preprocessing ",
      "in Fold ",
      k,
      call. = FALSE
    )
  }
  
  
  # ==========================================================
  # MODEL 1: LOGISTIC REGRESSION
  # ==========================================================
  
  cat("  Logistic Regression...\n")
  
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
    k
  )
  
  
  # ==========================================================
  # MODEL 2: RANDOM FOREST
  # ==========================================================
  
  cat("  Random Forest...\n")
  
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
    k
  )
  
  
  # ==========================================================
  # MODEL 3: DECISION TREE
  # ==========================================================
  
  cat("  Decision Tree...\n")
  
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
    k
  )
  
  
  # ==========================================================
  # MODEL 4: XGBOOST
  # ==========================================================
  
  cat("  XGBoost...\n")
  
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
    k
  )
  
  
  # ==========================================================
  # MODEL 5: SUPPORT VECTOR MACHINE
  # ==========================================================
  
  cat("  Support Vector Machine...\n")
  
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
  
  svm_y <- train_scaled$CVD
  
  svm_gamma <- 1 /
    ncol(
      svm_matrix$train
    )
  
  set.seed(
    6000 + k
  )
  
  model_svm <- e1071::svm(
    x = svm_matrix$train,
    y = svm_y,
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
    k
  )
  
  
  # ==========================================================
  # MODEL 6: NEURAL NETWORK
  # ==========================================================
  
  cat("  Neural Network...\n")
  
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
    k
  )
  
  
  # ==========================================================
  # MODEL 7: k-NEAREST NEIGHBOURS
  # ==========================================================
  
  cat("  k-Nearest Neighbours...\n")
  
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
    1 - knn_vote_prob
  )
  
  p_knn <- validate_probability(
    p_knn,
    nrow(assessment_raw),
    "kNN",
    k
  )
  
  
  # ==========================================================
  # MODEL 8: ADABOOST
  # ==========================================================
  
  cat("  AdaBoost...\n")
  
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
    k
  )
  
  
  # ==========================================================
  # MODEL 9: NAIVE BAYES
  # ==========================================================
  
  cat("  Naive Bayes...\n")
  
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
    k
  )
  
  
  # ==========================================================
  # 14G. WRITE OOF PROBABILITIES INTO ORIGINAL ROW POSITIONS
  # ==========================================================
  
  oof_predictions$Logistic[
    assessment_idx
  ] <- p_logit
  
  oof_predictions$RandomForest[
    assessment_idx
  ] <- p_rf
  
  oof_predictions$DecisionTree[
    assessment_idx
  ] <- p_tree
  
  oof_predictions$XGBoost[
    assessment_idx
  ] <- p_xgb
  
  oof_predictions$SVM[
    assessment_idx
  ] <- p_svm
  
  oof_predictions$NeuralNet[
    assessment_idx
  ] <- p_nn
  
  oof_predictions$kNN[
    assessment_idx
  ] <- p_knn
  
  oof_predictions$AdaBoost[
    assessment_idx
  ] <- p_ada
  
  oof_predictions$NaiveBayes[
    assessment_idx
  ] <- p_nb
  
  
  # ==========================================================
  # 14H. FOLD-LEVEL AUC FOR QUALITY CONTROL ONLY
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
  
  fold_auc <- purrr::map_dfr(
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
        AUC = as.numeric(
          pROC::auc(
            roc_obj
          )
        )
      )
    }
  )
  
  fold_auc_list[[k]] <- fold_auc
  
  
  # ==========================================================
  # 14I. SAVE FOLD DIAGNOSTICS
  # ==========================================================
  
  fold_diagnostics[[k]] <- tibble::tibble(
    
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
            analysis_raw$CVD ==
              "Yes"
          ),
        2
      ),
    
    Analysis_after_SMOTENC_CVD_pct =
      round(
        100 *
          mean(
            train_unscaled$CVD ==
              "Yes"
          ),
        2
      ),
    
    Assessment_CVD_pct =
      round(
        100 *
          mean(
            assessment_raw$CVD ==
              "Yes"
          ),
        2
      ),
    
    Participant_overlap_n =
      length(
        overlap_ids
      )
  )
  
  
  # ----------------------------------------------------------
  # 14J. SAVE INTERMEDIATE OOF OBJECT AFTER EACH FOLD
  # ----------------------------------------------------------
  
  saveRDS(
    oof_predictions,
    here::here(
      "artifacts",
      "oof_predictions_intermediate.rds"
    )
  )
  
  cat(
    "Fold ",
    k,
    " completed successfully.\n",
    sep = ""
  )
}


# ============================================================
# 15. COMBINE FOLD DIAGNOSTICS
# ============================================================

fold_diagnostics_df <- dplyr::bind_rows(
  fold_diagnostics
)

fold_auc_df <- dplyr::bind_rows(
  fold_auc_list
)

readr::write_csv(
  fold_diagnostics_df,
  here::here(
    "tables",
    "base_model_fold_diagnostics.csv"
  )
)

readr::write_csv(
  fold_auc_df,
  here::here(
    "tables",
    "base_model_fold_auc.csv"
  )
)


# ============================================================
# 16. CRITICAL OOF COMPLETENESS CHECK
# ============================================================

prediction_columns <- model_names

oof_missing_summary <- tibble::tibble(
  Model = prediction_columns,
  Missing_n = vapply(
    oof_predictions[
      prediction_columns
    ],
    function(x) {
      sum(
        is.na(x)
      )
    },
    integer(1)
  )
)

cat(
  "\n============================================\n"
)

cat(
  "OOF COMPLETENESS CHECK\n"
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
    "OOF prediction matrix contains missing probabilities.",
    call. = FALSE
  )
}


# ============================================================
# 17. OOF DIMENSION CHECK
# ============================================================

oof_dimension_check <- tibble::tibble(
  
  metric = c(
    "Training participants",
    "OOF rows",
    "Unique OOF RANDID",
    "Number of base models",
    "Rows with complete probabilities"
  ),
  
  value = c(
    nrow(train_raw),
    
    nrow(
      oof_predictions
    ),
    
    dplyr::n_distinct(
      oof_predictions$RANDID
    ),
    
    length(
      model_names
    ),
    
    sum(
      stats::complete.cases(
        oof_predictions[
          model_names
        ]
      )
    )
  )
)

cat(
  "\n============================================\n"
)

cat(
  "OOF DIMENSION CHECK\n"
)

cat(
  "============================================\n"
)

print(
  oof_dimension_check
)

if (
  nrow(oof_predictions) !=
  nrow(train_raw)
) {
  
  stop(
    "OOF row count does not match training cohort.",
    call. = FALSE
  )
}

if (
  dplyr::n_distinct(
    oof_predictions$RANDID
  ) !=
  nrow(train_raw)
) {
  
  stop(
    "OOF RANDID count does not match training cohort.",
    call. = FALSE
  )
}


# ============================================================
# 18. PROBABILITY RANGE CHECK
# ============================================================

probability_range <- purrr::map_dfr(
  model_names,
  function(m) {
    
    tibble::tibble(
      Model = m,
      Min = min(
        oof_predictions[[m]],
        na.rm = TRUE
      ),
      Median = stats::median(
        oof_predictions[[m]],
        na.rm = TRUE
      ),
      Mean = mean(
        oof_predictions[[m]],
        na.rm = TRUE
      ),
      Max = max(
        oof_predictions[[m]],
        na.rm = TRUE
      )
    )
  }
)

cat(
  "\n============================================\n"
)

cat(
  "OOF PROBABILITY RANGES\n"
)

cat(
  "============================================\n"
)

print(
  probability_range,
  width = Inf
)

readr::write_csv(
  probability_range,
  here::here(
    "tables",
    "oof_probability_ranges.csv"
  )
)


# ============================================================
# 19. OVERALL OOF AUC FOR BASE MODELS
# ============================================================
#
# These are TRAINING OOF discrimination estimates.
# They are NOT the final independent test-set results.

oof_auc <- purrr::map_dfr(
  model_names,
  function(m) {
    
    roc_obj <- pROC::roc(
      response =
        oof_predictions$CVD,
      
      predictor =
        oof_predictions[[m]],
      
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
      Model = m,
      OOF_AUC = auc_value,
      CI_Lower = auc_ci[1],
      CI_Upper = auc_ci[3]
    )
  }
)

oof_auc <- oof_auc %>%
  dplyr::arrange(
    dplyr::desc(
      OOF_AUC
    )
  )

cat(
  "\n============================================\n"
)

cat(
  "TRAINING OOF AUC - QUALITY CONTROL\n"
)

cat(
  "============================================\n"
)

print(
  oof_auc
)

readr::write_csv(
  oof_auc,
  here::here(
    "tables",
    "base_model_oof_auc.csv"
  )
)


# ============================================================
# 20. BASE-MODEL PREDICTION CORRELATION
# ============================================================
#
# Useful later for interpreting whether stacking adds
# information beyond highly correlated base learners.

oof_correlation <- stats::cor(
  oof_predictions[
    model_names
  ],
  use = "pairwise.complete.obs",
  method = "pearson"
)

readr::write_csv(
  as.data.frame(
    oof_correlation
  ) %>%
    tibble::rownames_to_column(
      "Model"
    ),
  here::here(
    "tables",
    "base_model_oof_probability_correlations.csv"
  )
)


# ============================================================
# 21. SAVE FINAL OOF ARTIFACT
# ============================================================

saveRDS(
  oof_predictions,
  here::here(
    "artifacts",
    "base_model_oof_predictions.rds"
  )
)

readr::write_csv(
  oof_predictions,
  here::here(
    "tables",
    "base_model_oof_predictions.csv"
  )
)


# ============================================================
# 22. SAVE OOF MODEL METADATA
# ============================================================

oof_metadata <- list(
  
  training_n =
    nrow(train_raw),
  
  number_of_folds =
    5,
  
  fold_seed =
    42,
  
  base_models =
    model_names,
  
  preprocessing =
    paste(
      "Fold-specific median/mode imputation;",
      "SMOTENC applied only to analysis folds;",
      "normalization for SVM, Neural Network and kNN."
    ),
  
  purpose =
    paste(
      "OOF probabilities for training the",
      "logistic-regression stacking meta-learner."
    ),
  
  independent_test_used =
    FALSE,
  
  threshold_optimization_performed =
    FALSE
)

saveRDS(
  oof_metadata,
  here::here(
    "artifacts",
    "base_model_oof_metadata.rds"
  )
)


# ============================================================
# 23. SAVE SESSION INFORMATION
# ============================================================

writeLines(
  capture.output(
    sessionInfo()
  ),
  here::here(
    "logs",
    "sessionInfo_script05.txt"
  )
)


# ============================================================
# 24. HUMAN-READABLE REPORT
# ============================================================

report_path <- here::here(
  "logs",
  "base_model_training_oof_report.txt"
)

sink(
  report_path
)

cat(
  "BASE MODEL TRAINING AND OOF PREDICTION REPORT\n"
)

cat(
  "=============================================\n\n"
)

cat(
  "Training participants: ",
  nrow(train_raw),
  "\n",
  sep = ""
)

cat(
  "Cross-validation folds: 5\n"
)

cat(
  "Base models: 9\n\n"
)

cat(
  "Preprocessing:\n",
  "- Median imputation for continuous predictors\n",
  "- Mode imputation for categorical predictors\n",
  "- SMOTENC within analysis folds only\n",
  "- Normalization for SVM, Neural Network and kNN\n\n",
  sep = ""
)

cat(
  "Fold diagnostics:\n"
)

print(
  fold_diagnostics_df
)

cat(
  "\nOOF completeness:\n"
)

print(
  oof_missing_summary
)

cat(
  "\nOOF dimension check:\n"
)

print(
  oof_dimension_check
)

cat(
  "\nOOF probability ranges:\n"
)

print(
  probability_range
)

cat(
  "\nOOF AUC estimates:\n"
)

print(
  oof_auc
)

sink()


# ============================================================
# 25. FINAL CONSOLE SUMMARY
# ============================================================

cat(
  "\n============================================\n"
)

cat(
  "SCRIPT 05 COMPLETE\n"
)

cat(
  "============================================\n\n"
)

cat(
  "OOF participants: ",
  nrow(
    oof_predictions
  ),
  "\n",
  sep = ""
)

cat(
  "Base-model probability columns: ",
  length(
    model_names
  ),
  "\n",
  sep = ""
)

cat(
  "Missing OOF probabilities: ",
  sum(
    is.na(
      as.matrix(
        oof_predictions[
          model_names
        ]
      )
    )
  ),
  "\n\n",
  sep = ""
)

cat(
  "Main OOF artifact:\n",
  "  artifacts/base_model_oof_predictions.rds\n\n",
  sep = ""
)

cat(
  "Important tables:\n",
  "  tables/base_model_oof_auc.csv\n",
  "  tables/base_model_fold_auc.csv\n",
  "  tables/oof_probability_ranges.csv\n",
  "  tables/base_model_oof_probability_correlations.csv\n",
  "  tables/base_model_hyperparameters.csv\n\n",
  sep = ""
)

cat(
  "Independent test set used: NO\n"
)

cat(
  "Stacking meta-learner fitted: NO\n"
)

cat(
  "Threshold optimization performed: NO\n\n"
)

cat(
  "Next step:\n",
  "Validate OOF outputs before fitting the stacking meta-learner.\n"
)