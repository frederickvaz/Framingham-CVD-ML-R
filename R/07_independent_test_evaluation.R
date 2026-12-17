# ============================================================
# 07_independent_test_evaluation.R
# Framingham CVD ML Study - Peer Review Revision
#
# Purpose:
#   1. Perform the first formal independent test-set evaluation
#   2. Calculate ROC-AUC with 95% CI
#   3. Calculate PR-AUC
#   4. Calculate classification metrics at threshold = 0.50
#   5. Calculate Brier score
#   6. Assess calibration intercept and calibration slope
#   7. Perform DeLong comparison:
#        Logistic Regression vs Stacked Model
#   8. Save publication-ready evaluation tables
#
# IMPORTANT:
#   - NO threshold optimization here
#   - NO model refitting here
#   - NO calibration model is used to alter predictions
#   - NO test-set-driven model selection
#   - Test set is evaluated exactly as frozen in Script 06
#
# Threshold optimization using OOF training predictions
# will be performed separately in Script 08.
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
  "pROC",
  "PRROC",
  "caret"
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

cat("\n============================================\n")
cat("INDEPENDENT TEST-SET EVALUATION\n")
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

dir.create(
  here::here("figures"),
  showWarnings = FALSE
)


# ------------------------------------------------------------
# 2. LOAD FINAL TEST PROBABILITIES
# ------------------------------------------------------------

test_prob_path <- here::here(
  "artifacts",
  "final_test_probabilities.rds"
)

if (!file.exists(test_prob_path)) {
  
  stop(
    paste0(
      "Missing:\n",
      test_prob_path,
      "\nRun Script 06 first."
    ),
    call. = FALSE
  )
}

test_probs <- readRDS(
  test_prob_path
)

cat(
  "Independent test participants loaded: ",
  nrow(test_probs),
  "\n",
  sep = ""
)


# ------------------------------------------------------------
# 3. DEFINE MODEL NAMES
# ------------------------------------------------------------

model_names <- c(
  "Logistic",
  "RandomForest",
  "DecisionTree",
  "XGBoost",
  "SVM",
  "NeuralNet",
  "kNN",
  "AdaBoost",
  "NaiveBayes",
  "Stacked"
)


# ------------------------------------------------------------
# 4. VALIDATE TEST PROBABILITY OBJECT
# ------------------------------------------------------------

required_vars <- c(
  "RANDID",
  "CVD",
  model_names
)

missing_vars <- setdiff(
  required_vars,
  names(test_probs)
)

if (length(missing_vars) > 0) {
  
  stop(
    "Test probability object missing variables: ",
    paste(
      missing_vars,
      collapse = ", "
    ),
    call. = FALSE
  )
}

if (nrow(test_probs) != 1330) {
  
  stop(
    "Expected 1,330 independent test participants; found ",
    nrow(test_probs),
    ".",
    call. = FALSE
  )
}

if (anyDuplicated(test_probs$RANDID)) {
  
  stop(
    "Duplicate RANDID detected in independent test set.",
    call. = FALSE
  )
}

test_probs$CVD <- factor(
  test_probs$CVD,
  levels = c(
    "No",
    "Yes"
  )
)

if (anyNA(test_probs$CVD)) {
  
  stop(
    "Unexpected CVD coding in test data.",
    call. = FALSE
  )
}

if (
  anyNA(
    test_probs[
      model_names
    ]
  )
) {
  
  stop(
    "Missing model probabilities detected in independent test data.",
    call. = FALSE
  )
}


# ------------------------------------------------------------
# 5. BASIC TEST-SET SUMMARY
# ------------------------------------------------------------

test_set_summary <- tibble::tibble(
  
  Metric = c(
    "Independent test participants",
    "CVD = No",
    "CVD = Yes",
    "CVD prevalence (%)"
  ),
  
  Value = c(
    nrow(test_probs),
    
    sum(
      test_probs$CVD == "No"
    ),
    
    sum(
      test_probs$CVD == "Yes"
    ),
    
    round(
      100 *
        mean(
          test_probs$CVD == "Yes"
        ),
      2
    )
  )
)

cat(
  "\n============================================\n"
)

cat(
  "INDEPENDENT TEST-SET SUMMARY\n"
)

cat(
  "============================================\n"
)

print(
  test_set_summary
)

readr::write_csv(
  test_set_summary,
  here::here(
    "tables",
    "independent_test_set_summary.csv"
  )
)


# ============================================================
# 6. HELPER: CONFUSION-MATRIX METRICS
# ============================================================

classification_metrics <- function(
    truth,
    prob,
    threshold = 0.50
) {
  
  truth <- factor(
    truth,
    levels = c("No", "Yes")
  )
  
  pred <- factor(
    ifelse(
      prob >= threshold,
      "Yes",
      "No"
    ),
    levels = c("No", "Yes")
  )
  
  # Confusion-matrix counts
  tp <- sum(
    pred == "Yes" &
      truth == "Yes"
  )
  
  tn <- sum(
    pred == "No" &
      truth == "No"
  )
  
  fp <- sum(
    pred == "Yes" &
      truth == "No"
  )
  
  fn <- sum(
    pred == "No" &
      truth == "Yes"
  )
  
  
  # ----------------------------------------------------------
  # Sensitivity
  # ----------------------------------------------------------
  
  sensitivity <- ifelse(
    tp + fn == 0,
    NA_real_,
    tp / (tp + fn)
  )
  
  
  # ----------------------------------------------------------
  # Specificity
  # ----------------------------------------------------------
  
  specificity <- ifelse(
    tn + fp == 0,
    NA_real_,
    tn / (tn + fp)
  )
  
  
  # ----------------------------------------------------------
  # Positive Predictive Value
  # ----------------------------------------------------------
  
  ppv <- ifelse(
    tp + fp == 0,
    NA_real_,
    tp / (tp + fp)
  )
  
  
  # ----------------------------------------------------------
  # Negative Predictive Value
  # ----------------------------------------------------------
  
  npv <- ifelse(
    tn + fn == 0,
    NA_real_,
    tn / (tn + fn)
  )
  
  
  # ----------------------------------------------------------
  # Accuracy
  # ----------------------------------------------------------
  
  accuracy <- (
    tp + tn
  ) / (
    tp + tn + fp + fn
  )
  
  
  # ----------------------------------------------------------
  # F1 score
  # ----------------------------------------------------------
  
  f1 <- ifelse(
    is.na(ppv) |
      is.na(sensitivity) |
      (ppv + sensitivity) == 0,
    NA_real_,
    2 * ppv * sensitivity /
      (ppv + sensitivity)
  )
  
  
  # ----------------------------------------------------------
  # Balanced accuracy
  # ----------------------------------------------------------
  
  balanced_accuracy <- mean(
    c(
      sensitivity,
      specificity
    ),
    na.rm = TRUE
  )
  
  
  # ----------------------------------------------------------
  # Matthews Correlation Coefficient
  # ----------------------------------------------------------
  #
  # Explicit conversion to numeric/double prevents integer
  # overflow when the four denominator terms are multiplied.
  
  tp_d <- as.numeric(tp)
  tn_d <- as.numeric(tn)
  fp_d <- as.numeric(fp)
  fn_d <- as.numeric(fn)
  
  mcc_denominator <- sqrt(
    (tp_d + fp_d) *
      (tp_d + fn_d) *
      (tn_d + fp_d) *
      (tn_d + fn_d)
  )
  
  mcc <- ifelse(
    mcc_denominator == 0,
    NA_real_,
    (
      tp_d * tn_d -
        fp_d * fn_d
    ) /
      mcc_denominator
  )
  
  
  # ----------------------------------------------------------
  # Return results
  # ----------------------------------------------------------
  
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
# 7. HELPER: ROC-AUC + 95% CI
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
  
  list(
    roc = roc_obj,
    
    auc =
      auc_value,
    
    ci_lower =
      auc_ci[1],
    
    ci_upper =
      auc_ci[3]
  )
}


# ============================================================
# 8. HELPER: PR-AUC
# ============================================================

pr_auc_metric <- function(
    truth,
    prob
) {
  
  scores_positive <- prob[
    truth == "Yes"
  ]
  
  scores_negative <- prob[
    truth == "No"
  ]
  
  pr_obj <- PRROC::pr.curve(
    
    scores.class0 =
      scores_positive,
    
    scores.class1 =
      scores_negative,
    
    curve = TRUE
  )
  
  list(
    pr = pr_obj,
    
    auc =
      as.numeric(
        pr_obj$auc.integral
      )
  )
}


# ============================================================
# 9. HELPER: BRIER SCORE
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
      prob - y
    )^2
  )
}


# ============================================================
# 10. HELPER: CALIBRATION INTERCEPT / SLOPE
# ============================================================
#
# Calibration intercept:
#   Fit y ~ offset(logit(p))
#
# Ideal intercept = 0
#
# Calibration slope:
#   Fit y ~ logit(p)
#
# Ideal slope = 1
#
# Probabilities are clipped slightly away from 0 and 1
# solely to permit finite logit transformation.

calibration_metrics <- function(
    truth,
    prob
) {
  
  y <- ifelse(
    truth == "Yes",
    1,
    0
  )
  
  eps <- 1e-6
  
  p_clip <- pmin(
    pmax(
      prob,
      eps
    ),
    1 - eps
  )
  
  lp <- stats::qlogis(
    p_clip
  )
  
  
  # Calibration intercept
  intercept_fit <- stats::glm(
    y ~ 1 +
      offset(
        lp
      ),
    family = stats::binomial()
  )
  
  calibration_intercept <- as.numeric(
    stats::coef(
      intercept_fit
    )[
      1
    ]
  )
  
  
  # Calibration slope
  slope_fit <- stats::glm(
    y ~ lp,
    family = stats::binomial()
  )
  
  calibration_slope <- as.numeric(
    stats::coef(
      slope_fit
    )[
      "lp"
    ]
  )
  
  calibration_intercept_se <- summary(
    intercept_fit
  )$coefficients[
    1,
    "Std. Error"
  ]
  
  calibration_slope_se <- summary(
    slope_fit
  )$coefficients[
    "lp",
    "Std. Error"
  ]
  
  
  tibble::tibble(
    
    Calibration_Intercept =
      calibration_intercept,
    
    Calibration_Intercept_CI_Lower =
      calibration_intercept -
      1.96 *
      calibration_intercept_se,
    
    Calibration_Intercept_CI_Upper =
      calibration_intercept +
      1.96 *
      calibration_intercept_se,
    
    Calibration_Slope =
      calibration_slope,
    
    Calibration_Slope_CI_Lower =
      calibration_slope -
      1.96 *
      calibration_slope_se,
    
    Calibration_Slope_CI_Upper =
      calibration_slope +
      1.96 *
      calibration_slope_se
  )
}


# ============================================================
# 11. EVALUATE ALL 10 MODELS
# ============================================================

model_evaluation_list <- list()

roc_objects <- list()

pr_objects <- list()


for (m in model_names) {
  
  cat(
    "Evaluating ",
    m,
    "...\n",
    sep = ""
  )
  
  
  prob <- test_probs[[m]]
  
  
  # ROC
  roc_result <- roc_auc_metrics(
    truth =
      test_probs$CVD,
    
    prob =
      prob
  )
  
  
  roc_objects[[m]] <- roc_result$roc
  
  
  # PR-AUC
  pr_result <- pr_auc_metric(
    truth =
      test_probs$CVD,
    
    prob =
      prob
  )
  
  
  pr_objects[[m]] <- pr_result$pr
  
  
  # Classification @ 0.50
  class_result <- classification_metrics(
    truth =
      test_probs$CVD,
    
    prob =
      prob,
    
    threshold =
      0.50
  )
  
  
  # Brier
  brier <- brier_score(
    truth =
      test_probs$CVD,
    
    prob =
      prob
  )
  
  
  # Calibration
  calibration <- calibration_metrics(
    truth =
      test_probs$CVD,
    
    prob =
      prob
  )
  
  
  model_evaluation_list[[m]] <- dplyr::bind_cols(
    
    tibble::tibble(
      Model = m,
      
      ROC_AUC =
        roc_result$auc,
      
      ROC_AUC_CI_Lower =
        roc_result$ci_lower,
      
      ROC_AUC_CI_Upper =
        roc_result$ci_upper,
      
      PR_AUC =
        pr_result$auc,
      
      Brier_Score =
        brier
    ),
    
    class_result,
    
    calibration
  )
}


model_evaluation <- dplyr::bind_rows(
  model_evaluation_list
)


# ============================================================
# 12. ORDER MODELS BY ROC-AUC
# ============================================================

model_evaluation <- model_evaluation %>%
  dplyr::arrange(
    dplyr::desc(
      ROC_AUC
    )
  )


# ============================================================
# 13. DISPLAY COMPLETE EVALUATION TABLE
# ============================================================

cat(
  "\n============================================\n"
)

cat(
  "INDEPENDENT TEST-SET MODEL PERFORMANCE\n"
)

cat(
  "============================================\n"
)

print(
  model_evaluation,
  width = Inf,
  n = Inf
)


# ============================================================
# 14. SAVE COMPLETE MODEL EVALUATION
# ============================================================

readr::write_csv(
  model_evaluation,
  here::here(
    "tables",
    "independent_test_model_evaluation_complete.csv"
  )
)

saveRDS(
  model_evaluation,
  here::here(
    "artifacts",
    "independent_test_model_evaluation_complete.rds"
  )
)


# ============================================================
# 15. PUBLICATION-FRIENDLY MAIN PERFORMANCE TABLE
# ============================================================

publication_performance_table <- model_evaluation %>%
  dplyr::transmute(
    
    Model,
    
    `ROC-AUC` =
      round(
        ROC_AUC,
        3
      ),
    
    `95% CI lower` =
      round(
        ROC_AUC_CI_Lower,
        3
      ),
    
    `95% CI upper` =
      round(
        ROC_AUC_CI_Upper,
        3
      ),
    
    `PR-AUC` =
      round(
        PR_AUC,
        3
      ),
    
    Accuracy =
      round(
        Accuracy,
        3
      ),
    
    Sensitivity =
      round(
        Sensitivity,
        3
      ),
    
    Specificity =
      round(
        Specificity,
        3
      ),
    
    PPV =
      round(
        PPV,
        3
      ),
    
    NPV =
      round(
        NPV,
        3
      ),
    
    F1 =
      round(
        F1,
        3
      ),
    
    MCC =
      round(
        MCC,
        3
      ),
    
    `Balanced accuracy` =
      round(
        Balanced_Accuracy,
        3
      ),
    
    `Brier score` =
      round(
        Brier_Score,
        3
      )
  )

cat(
  "\n============================================\n"
)

cat(
  "PUBLICATION PERFORMANCE TABLE\n"
)

cat(
  "============================================\n"
)

print(
  publication_performance_table,
  width = Inf,
  n = Inf
)

readr::write_csv(
  publication_performance_table,
  here::here(
    "tables",
    "publication_model_performance_table.csv"
  )
)


# ============================================================
# 16. CALIBRATION SUMMARY TABLE
# ============================================================

calibration_table <- model_evaluation %>%
  dplyr::select(
    
    Model,
    
    Brier_Score,
    
    Calibration_Intercept,
    
    Calibration_Intercept_CI_Lower,
    
    Calibration_Intercept_CI_Upper,
    
    Calibration_Slope,
    
    Calibration_Slope_CI_Lower,
    
    Calibration_Slope_CI_Upper
  ) %>%
  
  dplyr::mutate(
    dplyr::across(
      where(
        is.numeric
      ),
      ~ round(
        .x,
        3
      )
    )
  )


cat(
  "\n============================================\n"
)

cat(
  "CALIBRATION SUMMARY\n"
)

cat(
  "============================================\n"
)

print(
  calibration_table,
  width = Inf,
  n = Inf
)

readr::write_csv(
  calibration_table,
  here::here(
    "tables",
    "independent_test_calibration_summary.csv"
  )
)


# ============================================================
# 17. CONFUSION-MATRIX COUNTS TABLE
# ============================================================

confusion_counts <- model_evaluation %>%
  dplyr::select(
    
    Model,
    
    Threshold,
    
    TP,
    
    TN,
    
    FP,
    
    FN
  )

cat(
  "\n============================================\n"
)

cat(
  "CONFUSION-MATRIX COUNTS @ 0.50\n"
)

cat(
  "============================================\n"
)

print(
  confusion_counts,
  n = Inf
)

readr::write_csv(
  confusion_counts,
  here::here(
    "tables",
    "independent_test_confusion_counts_threshold_050.csv"
  )
)


# ============================================================
# 18. FORMAL DELONG COMPARISON:
#     LOGISTIC VS STACKED
# ============================================================

roc_logistic <- roc_objects[["Logistic"]]

roc_stacked <- roc_objects[["Stacked"]]

delong_logistic_vs_stacked <- pROC::roc.test(
  
  roc_logistic,
  
  roc_stacked,
  
  paired = TRUE,
  
  method = "delong"
)


delong_table <- tibble::tibble(
  
  Comparison =
    "Logistic vs Stacked",
  
  Logistic_AUC =
    as.numeric(
      pROC::auc(
        roc_logistic
      )
    ),
  
  Stacked_AUC =
    as.numeric(
      pROC::auc(
        roc_stacked
      )
    ),
  
  AUC_Difference =
    as.numeric(
      pROC::auc(
        roc_logistic
      )
    ) -
    as.numeric(
      pROC::auc(
        roc_stacked
      )
    ),
  
  Test_Statistic =
    as.numeric(
      delong_logistic_vs_stacked$
        statistic
    ),
  
  p_value =
    as.numeric(
      delong_logistic_vs_stacked$
        p.value
    )
)


cat(
  "\n============================================\n"
)

cat(
  "DELONG TEST: LOGISTIC VS STACKED\n"
)

cat(
  "============================================\n"
)

print(
  delong_table,
  width = Inf
)

readr::write_csv(
  delong_table,
  here::here(
    "tables",
    "delong_logistic_vs_stacked.csv"
  )
)


# ============================================================
# 19. ROC CURVE DATA FOR ALL MODELS
# ============================================================

roc_curve_data <- purrr::map_dfr(
  
  model_names,
  
  function(m) {
    
    roc_obj <- roc_objects[[m]]
    
    tibble::tibble(
      
      Model =
        m,
      
      Specificity =
        roc_obj$specificities,
      
      Sensitivity =
        roc_obj$sensitivities,
      
      FPR =
        1 -
        Specificity
    )
  }
)

readr::write_csv(
  roc_curve_data,
  here::here(
    "tables",
    "independent_test_roc_curve_data.csv"
  )
)


# ============================================================
# 20. PR CURVE DATA FOR ALL MODELS
# ============================================================

pr_curve_data <- purrr::map_dfr(
  
  model_names,
  
  function(m) {
    
    pr_obj <- pr_objects[[m]]
    
    tibble::tibble(
      
      Model =
        m,
      
      Recall =
        pr_obj$curve[
          ,
          1
        ],
      
      Precision =
        pr_obj$curve[
          ,
          2
        ]
    )
  }
)

readr::write_csv(
  pr_curve_data,
  here::here(
    "tables",
    "independent_test_pr_curve_data.csv"
  )
)

# ============================================================
# 21. CALIBRATION PLOT DATA
# ============================================================
#
# Decile-based observed-vs-predicted calibration summaries.
#
# This is descriptive only.
# No recalibration is performed.
# ==========================================================
calibration_plot_data <- purrr::map_dfr(
  model_names,
  function(m) {
    
    temp <- tibble::tibble(
      truth = ifelse(
        test_probs$CVD == "Yes",
        1,
        0
      ),
      probability = test_probs[[m]]
    )
    
    temp <- temp %>%
      dplyr::mutate(
        calibration_group = dplyr::ntile(
          probability,
          10
        )
      )
    
    temp %>%
      dplyr::group_by(
        calibration_group
      ) %>%
      dplyr::summarise(
        N = dplyr::n(),
        Mean_Predicted = mean(probability),
        Observed_Proportion = mean(truth),
        .groups = "drop"
      ) %>%
      dplyr::mutate(
        Model = m
      ) %>%
      dplyr::select(
        Model,
        calibration_group,
        N,
        Mean_Predicted,
        Observed_Proportion
      )
  }
)

readr::write_csv(
  calibration_plot_data,
  here::here(
    "tables",
    "independent_test_calibration_plot_data.csv"
  )
)

# ============================================================
# 22. SAVE ROC / PR OBJECTS
# ============================================================

saveRDS(
  roc_objects,
  here::here(
    "artifacts",
    "independent_test_roc_objects.rds"
  )
)

saveRDS(
  pr_objects,
  here::here(
    "artifacts",
    "independent_test_pr_objects.rds"
  )
)


# ============================================================
# 23. SAVE EVALUATION METADATA
# ============================================================

evaluation_metadata <- list(
  
  evaluation_dataset =
    "Frozen independent 30% participant-level test set",
  
  evaluation_n =
    nrow(
      test_probs
    ),
  
  event_n =
    sum(
      test_probs$CVD == "Yes"
    ),
  
  non_event_n =
    sum(
      test_probs$CVD == "No"
    ),
  
  prevalence =
    mean(
      test_probs$CVD == "Yes"
    ),
  
  number_of_models =
    length(
      model_names
    ),
  
  classification_threshold =
    0.50,
  
  threshold_optimized =
    FALSE,
  
  metrics = c(
    "ROC-AUC",
    "95% CI for ROC-AUC",
    "PR-AUC",
    "Accuracy",
    "Sensitivity",
    "Specificity",
    "PPV",
    "NPV",
    "F1",
    "MCC",
    "Balanced Accuracy",
    "Brier Score",
    "Calibration Intercept",
    "Calibration Slope"
  ),
  
  auc_comparison =
    "Paired DeLong: Logistic vs Stacked"
)

saveRDS(
  evaluation_metadata,
  here::here(
    "artifacts",
    "independent_test_evaluation_metadata.rds"
  )
)


# ============================================================
# 24. SAVE SESSION INFORMATION
# ============================================================

writeLines(
  capture.output(
    sessionInfo()
  ),
  here::here(
    "logs",
    "sessionInfo_script07.txt"
  )
)


# ============================================================
# 25. HUMAN-READABLE REPORT
# ============================================================

report_path <- here::here(
  "logs",
  "independent_test_evaluation_report.txt"
)

sink(
  report_path
)

cat(
  "INDEPENDENT TEST-SET EVALUATION REPORT\n"
)

cat(
  "======================================\n\n"
)

cat(
  "Independent test N: ",
  nrow(
    test_probs
  ),
  "\n",
  sep = ""
)

cat(
  "CVD cases: ",
  sum(
    test_probs$CVD == "Yes"
  ),
  "\n",
  sep = ""
)

cat(
  "CVD non-cases: ",
  sum(
    test_probs$CVD == "No"
  ),
  "\n",
  sep = ""
)

cat(
  "CVD prevalence: ",
  round(
    100 *
      mean(
        test_probs$CVD == "Yes"
      ),
    2
  ),
  "%\n\n",
  sep = ""
)

cat(
  "Primary classification threshold: 0.50\n\n"
)

cat(
  "Complete model evaluation:\n"
)

print(
  model_evaluation
)

cat(
  "\nPublication performance table:\n"
)

print(
  publication_performance_table
)

cat(
  "\nCalibration summary:\n"
)

print(
  calibration_table
)

cat(
  "\nConfusion counts at threshold 0.50:\n"
)

print(
  confusion_counts
)

cat(
  "\nDeLong comparison: Logistic vs Stacked\n"
)

print(
  delong_table
)

cat(
  "\nIMPORTANT:\n"
)

cat(
  "No threshold was optimized using the independent test set.\n"
)

cat(
  "Threshold optimization will use training OOF predictions ",
  "in Script 08.\n"
)

cat(
  "Calibration statistics reported here are evaluations only; ",
  "no recalibration was performed.\n"
)

sink()


# ============================================================
# 26. FINAL CONSOLE SUMMARY
# ============================================================

cat(
  "\n============================================\n"
)

cat(
  "SCRIPT 07 COMPLETE\n"
)

cat(
  "============================================\n\n"
)

cat(
  "Independent test participants evaluated: ",
  nrow(
    test_probs
  ),
  "\n",
  sep = ""
)

cat(
  "Models evaluated: ",
  length(
    model_names
  ),
  "\n",
  sep = ""
)

cat(
  "Classification threshold used: 0.50\n\n"
)

cat(
  "Main outputs:\n",
  "  tables/publication_model_performance_table.csv\n",
  "  tables/independent_test_model_evaluation_complete.csv\n",
  "  tables/independent_test_calibration_summary.csv\n",
  "  tables/independent_test_confusion_counts_threshold_050.csv\n",
  "  tables/delong_logistic_vs_stacked.csv\n",
  "  tables/independent_test_roc_curve_data.csv\n",
  "  tables/independent_test_pr_curve_data.csv\n",
  "  tables/independent_test_calibration_plot_data.csv\n\n",
  sep = ""
)

cat(
  "Threshold optimization performed: NO\n"
)

cat(
  "Next step:\n",
  "Script 08 - derive Youden and maximum-F1 thresholds ",
  "from TRAINING OOF predictions only, then apply those ",
  "locked thresholds to the independent test set.\n"
)