# ============================================================
# 08_oof_threshold_optimization.R
# Framingham CVD ML Study - Peer Review Revision
#
# Purpose:
#   1. Derive classification thresholds using TRAINING OOF
#      predictions only
#   2. Derive:
#        a. Conventional threshold = 0.50
#        b. Youden-optimal threshold
#        c. Maximum-F1 threshold
#   3. Lock thresholds after OOF derivation
#   4. Apply locked thresholds to the independent test set
#   5. Compare threshold-dependent classification performance
#   6. Generate publication-ready threshold tables
#
# IMPORTANT:
#   - Threshold optimization uses TRAINING OOF predictions ONLY
#   - Independent test outcomes are NOT used to select thresholds
#   - Test set is used only after thresholds have been locked
#   - No model refitting occurs here
#   - No recalibration occurs here
#
# Models:
#   9 base models + stacked ensemble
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
  "pROC"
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
cat("OOF-DERIVED THRESHOLD OPTIMIZATION\n")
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
  here::here("figures"),
  showWarnings = FALSE
)

dir.create(
  here::here("logs"),
  showWarnings = FALSE
)


# ------------------------------------------------------------
# 2. LOAD TRAINING OOF PREDICTIONS
# ------------------------------------------------------------

oof_path <- here::here(
  "artifacts",
  "oof_predictions_with_stacked.rds"
)

if (!file.exists(oof_path)) {
  stop(
    paste0(
      "Missing:\n",
      oof_path,
      "\nRun Script 06 first."
    ),
    call. = FALSE
  )
}

oof <- readRDS(
  oof_path
)

cat(
  "Training OOF participants: ",
  nrow(oof),
  "\n",
  sep = ""
)


# ------------------------------------------------------------
# 3. LOAD FINAL INDEPENDENT TEST PROBABILITIES
# ------------------------------------------------------------

test_path <- here::here(
  "artifacts",
  "final_test_probabilities.rds"
)

if (!file.exists(test_path)) {
  stop(
    paste0(
      "Missing:\n",
      test_path,
      "\nRun Script 06 first."
    ),
    call. = FALSE
  )
}

test_probs <- readRDS(
  test_path
)

cat(
  "Independent test participants: ",
  nrow(test_probs),
  "\n\n",
  sep = ""
)


# ------------------------------------------------------------
# 4. DEFINE MODEL NAMES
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
# 5. VALIDATE DATASETS
# ------------------------------------------------------------

required_oof <- c(
  "RANDID",
  "CVD",
  model_names
)

required_test <- c(
  "RANDID",
  "CVD",
  model_names
)

missing_oof <- setdiff(
  required_oof,
  names(oof)
)

missing_test <- setdiff(
  required_test,
  names(test_probs)
)

if (length(missing_oof) > 0) {
  stop(
    "OOF data missing variables: ",
    paste(
      missing_oof,
      collapse = ", "
    ),
    call. = FALSE
  )
}

if (length(missing_test) > 0) {
  stop(
    "Test data missing variables: ",
    paste(
      missing_test,
      collapse = ", "
    ),
    call. = FALSE
  )
}

if (nrow(oof) != 3104) {
  stop(
    "Expected 3,104 OOF participants.",
    call. = FALSE
  )
}

if (nrow(test_probs) != 1330) {
  stop(
    "Expected 1,330 independent test participants.",
    call. = FALSE
  )
}

oof$CVD <- factor(
  oof$CVD,
  levels = c(
    "No",
    "Yes"
  )
)

test_probs$CVD <- factor(
  test_probs$CVD,
  levels = c(
    "No",
    "Yes"
  )
)

if (
  anyNA(
    oof$CVD
  ) ||
  anyNA(
    test_probs$CVD
  )
) {
  stop(
    "Unexpected CVD coding.",
    call. = FALSE
  )
}


# ============================================================
# 6. HELPER: CLASSIFICATION METRICS
# ============================================================

classification_metrics <- function(
    truth,
    prob,
    threshold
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
  
  
  # Convert to double precision before MCC calculation
  tp_d <- as.numeric(tp)
  tn_d <- as.numeric(tn)
  fp_d <- as.numeric(fp)
  fn_d <- as.numeric(fn)
  
  
  sensitivity <- ifelse(
    tp_d + fn_d == 0,
    NA_real_,
    tp_d /
      (
        tp_d + fn_d
      )
  )
  
  
  specificity <- ifelse(
    tn_d + fp_d == 0,
    NA_real_,
    tn_d /
      (
        tn_d + fp_d
      )
  )
  
  
  ppv <- ifelse(
    tp_d + fp_d == 0,
    NA_real_,
    tp_d /
      (
        tp_d + fp_d
      )
  )
  
  
  npv <- ifelse(
    tn_d + fn_d == 0,
    NA_real_,
    tn_d /
      (
        tn_d + fn_d
      )
  )
  
  
  accuracy <- (
    tp_d + tn_d
  ) /
    (
      tp_d +
        tn_d +
        fp_d +
        fn_d
    )
  
  
  f1 <- ifelse(
    is.na(ppv) |
      is.na(sensitivity) |
      (
        ppv +
          sensitivity
      ) == 0,
    NA_real_,
    2 *
      ppv *
      sensitivity /
      (
        ppv +
          sensitivity
      )
  )
  
  
  balanced_accuracy <- mean(
    c(
      sensitivity,
      specificity
    ),
    na.rm = TRUE
  )
  
  
  youden_index <- (
    sensitivity +
      specificity -
      1
  )
  
  
  mcc_denominator <- sqrt(
    (
      tp_d + fp_d
    ) *
      (
        tp_d + fn_d
      ) *
      (
        tn_d + fp_d
      ) *
      (
        tn_d + fn_d
      )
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
  
  
  tibble::tibble(
    
    Threshold =
      threshold,
    
    TP = tp,
    TN = tn,
    FP = fp,
    FN = fn,
    
    Accuracy =
      accuracy,
    
    Sensitivity =
      sensitivity,
    
    Specificity =
      specificity,
    
    PPV =
      ppv,
    
    NPV =
      npv,
    
    F1 =
      f1,
    
    MCC =
      mcc,
    
    Balanced_Accuracy =
      balanced_accuracy,
    
    Youden_Index =
      youden_index
  )
}


# ============================================================
# 7. HELPER: GENERATE EXACT CANDIDATE THRESHOLDS
# ============================================================
#
# Classification changes only when the threshold crosses an
# observed predicted probability.
#
# We therefore use:
#   - 0
#   - midpoints between adjacent unique probabilities
#   - 1
#
# This provides a deterministic and fine-grained search
# without depending on an arbitrary 0.01 grid.

make_candidate_thresholds <- function(
    prob
) {
  
  unique_prob <- sort(
    unique(
      as.numeric(
        prob
      )
    )
  )
  
  if (length(unique_prob) == 1) {
    return(
      unique_prob
    )
  }
  
  midpoints <- (
    unique_prob[-1] +
      unique_prob[
        -length(
          unique_prob
        )
      ]
  ) / 2
  
  
  thresholds <- sort(
    unique(
      c(
        0,
        midpoints,
        0.5,
        1
      )
    )
  )
  
  thresholds
}


# ============================================================
# 8. HELPER: SEARCH THRESHOLDS ON OOF DATA
# ============================================================

derive_oof_thresholds <- function(
    truth,
    prob
) {
  
  candidate_thresholds <-
    make_candidate_thresholds(
      prob
    )
  
  
  threshold_metrics <-
    purrr::map_dfr(
      candidate_thresholds,
      function(th) {
        
        classification_metrics(
          truth = truth,
          prob = prob,
          threshold = th
        )
      }
    )
  
  
  # ----------------------------------------------------------
  # Youden threshold
  # ----------------------------------------------------------
  
  max_youden <- max(
    threshold_metrics$Youden_Index,
    na.rm = TRUE
  )
  
  youden_candidates <-
    threshold_metrics %>%
    dplyr::filter(
      abs(
        Youden_Index -
          max_youden
      ) <
        1e-12
    )
  
  
  # Deterministic tie-break:
  # if multiple thresholds have the same Youden index,
  # choose the one with the largest balanced accuracy;
  # if still tied, choose the median threshold.
  
  max_ba_youden <- max(
    youden_candidates$
      Balanced_Accuracy,
    na.rm = TRUE
  )
  
  youden_candidates <-
    youden_candidates %>%
    dplyr::filter(
      abs(
        Balanced_Accuracy -
          max_ba_youden
      ) <
        1e-12
    )
  
  youden_threshold <- stats::median(
    youden_candidates$
      Threshold
  )
  
  
  # ----------------------------------------------------------
  # Maximum-F1 threshold
  # ----------------------------------------------------------
  
  max_f1 <- max(
    threshold_metrics$F1,
    na.rm = TRUE
  )
  
  f1_candidates <-
    threshold_metrics %>%
    dplyr::filter(
      abs(
        F1 -
          max_f1
      ) <
        1e-12
    )
  
  
  # Tie-break:
  # Prefer the threshold with higher balanced accuracy.
  # If still tied, use median threshold.
  
  max_ba_f1 <- max(
    f1_candidates$
      Balanced_Accuracy,
    na.rm = TRUE
  )
  
  f1_candidates <-
    f1_candidates %>%
    dplyr::filter(
      abs(
        Balanced_Accuracy -
          max_ba_f1
      ) <
        1e-12
    )
  
  f1_threshold <- stats::median(
    f1_candidates$
      Threshold
  )
  
  
  list(
    
    youden_threshold =
      as.numeric(
        youden_threshold
      ),
    
    f1_threshold =
      as.numeric(
        f1_threshold
      ),
    
    threshold_metrics =
      threshold_metrics
  )
}


# ============================================================
# 9. DERIVE THRESHOLDS FOR ALL MODELS USING OOF ONLY
# ============================================================

threshold_derivation_list <- list()

threshold_curve_list <- list()


for (m in model_names) {
  
  cat(
    "Deriving OOF thresholds for ",
    m,
    "...\n",
    sep = ""
  )
  
  result <- derive_oof_thresholds(
    truth =
      oof$CVD,
    
    prob =
      oof[[m]]
  )
  
  
  threshold_derivation_list[[m]] <- tibble::tibble(
    
    Model = m,
    
    Fixed_Threshold =
      0.50,
    
    Youden_Threshold =
      result$
      youden_threshold,
    
    F1_Threshold =
      result$
      f1_threshold
  )
  
  
  threshold_curve_list[[m]] <- result$
    threshold_metrics %>%
    dplyr::mutate(
      Model =
        m
    ) %>%
    dplyr::select(
      Model,
      dplyr::everything()
    )
}


threshold_summary <- dplyr::bind_rows(
  threshold_derivation_list
)


cat(
  "\n============================================\n"
)

cat(
  "OOF-DERIVED LOCKED THRESHOLDS\n"
)

cat(
  "============================================\n"
)

print(
  threshold_summary,
  width = Inf,
  n = Inf
)


readr::write_csv(
  threshold_summary,
  here::here(
    "tables",
    "oof_derived_thresholds.csv"
  )
)


# ============================================================
# 10. SAVE COMPLETE OOF THRESHOLD SEARCH CURVES
# ============================================================

threshold_curve_data <- dplyr::bind_rows(
  threshold_curve_list
)

readr::write_csv(
  threshold_curve_data,
  here::here(
    "tables",
    "oof_threshold_search_curves_all_models.csv"
  )
)


# ============================================================
# 11. EVALUATE OOF PERFORMANCE AT EACH SELECTED THRESHOLD
# ============================================================
#
# This table documents how each threshold performed in the
# training OOF data on which it was selected.
#
# It is NOT the independent evaluation table.

oof_selected_threshold_performance <-
  purrr::map_dfr(
    
    model_names,
    
    function(m) {
      
      th_row <- threshold_summary %>%
        dplyr::filter(
          Model == m
        )
      
      
      methods <- tibble::tibble(
        
        Method = c(
          "Fixed 0.50",
          "Youden",
          "Maximum F1"
        ),
        
        Threshold = c(
          0.50,
          th_row$
            Youden_Threshold,
          th_row$
            F1_Threshold
        )
      )
      
      
      purrr::map_dfr(
        seq_len(
          nrow(
            methods
          )
        ),
        function(i) {
          
          classification_metrics(
            
            truth =
              oof$CVD,
            
            prob =
              oof[[m]],
            
            threshold =
              methods$
              Threshold[i]
          ) %>%
            
            dplyr::mutate(
              
              Model = m,
              
              Method =
                methods$
                Method[i],
              
              Dataset =
                "Training OOF"
            ) %>%
            
            dplyr::select(
              Dataset,
              Model,
              Method,
              dplyr::everything()
            )
        }
      )
    }
  )


readr::write_csv(
  oof_selected_threshold_performance,
  here::here(
    "tables",
    "oof_selected_threshold_performance.csv"
  )
)


# ============================================================
# 12. APPLY LOCKED THRESHOLDS TO INDEPENDENT TEST SET
# ============================================================

test_threshold_performance <-
  purrr::map_dfr(
    
    model_names,
    
    function(m) {
      
      th_row <- threshold_summary %>%
        dplyr::filter(
          Model == m
        )
      
      
      methods <- tibble::tibble(
        
        Method = c(
          "Fixed 0.50",
          "Youden",
          "Maximum F1"
        ),
        
        Threshold = c(
          0.50,
          th_row$
            Youden_Threshold,
          th_row$
            F1_Threshold
        )
      )
      
      
      purrr::map_dfr(
        seq_len(
          nrow(
            methods
          )
        ),
        function(i) {
          
          classification_metrics(
            
            truth =
              test_probs$CVD,
            
            prob =
              test_probs[[m]],
            
            threshold =
              methods$
              Threshold[i]) %>%
            
            dplyr::mutate(
              
              Model = m,
              
              Method =
                methods$
                Method[i],
              
              Dataset =
                "Independent test"
            ) %>%
            
            dplyr::select(
              Dataset,
              Model,
              Method,
              dplyr::everything()
            )
        }
      )
    }
  )


cat(
  "\n============================================\n"
)

cat(
  "INDEPENDENT TEST PERFORMANCE AT LOCKED THRESHOLDS\n"
)

cat(
  "============================================\n"
)

print(
  test_threshold_performance,
  width = Inf,
  n = Inf
)


readr::write_csv(
  test_threshold_performance,
  here::here(
    "tables",
    "independent_test_locked_threshold_performance_all_models.csv"
  )
)


# ============================================================
# 13. STACKED MODEL THRESHOLD TABLE
# ============================================================
#
# This is likely to become the principal manuscript
# threshold-performance table.

stacked_threshold_table <-
  test_threshold_performance %>%
  
  dplyr::filter(
    Model == "Stacked"
  ) %>%
  
  dplyr::select(
    
    Method,
    
    Threshold,
    
    TP,
    TN,
    FP,
    FN,
    
    Accuracy,
    
    Sensitivity,
    
    Specificity,
    
    PPV,
    
    NPV,
    
    F1,
    
    MCC,
    
    Balanced_Accuracy
  )


cat(
  "\n============================================\n"
)

cat(
  "STACKED MODEL: INDEPENDENT TEST PERFORMANCE\n"
)

cat(
  "============================================\n"
)

print(
  stacked_threshold_table,
  width = Inf
)


readr::write_csv(
  stacked_threshold_table,
  here::here(
    "tables",
    "stacked_model_locked_threshold_performance.csv"
  )
)


# ============================================================
# 14. PUBLICATION-FRIENDLY STACKED THRESHOLD TABLE
# ============================================================

publication_stacked_threshold_table <-
  stacked_threshold_table %>%
  
  dplyr::transmute(
    
    `Threshold strategy` =
      Method,
    
    Threshold =
      round(
        Threshold,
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
    
    Accuracy =
      round(
        Accuracy,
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
      )
  )


cat(
  "\n============================================\n"
)

cat(
  "PUBLICATION STACKED THRESHOLD TABLE\n"
)

cat(
  "============================================\n"
)

print(
  publication_stacked_threshold_table,
  width = Inf
)


readr::write_csv(
  publication_stacked_threshold_table,
  here::here(
    "tables",
    "publication_stacked_threshold_table.csv"
  )
)


# ============================================================
# 15. LOGISTIC MODEL THRESHOLD TABLE
# ============================================================
#
# Useful because Logistic Regression is currently the strongest
# discrimination model.

publication_logistic_threshold_table <-
  test_threshold_performance %>%
  
  dplyr::filter(
    Model == "Logistic"
  ) %>%
  
  dplyr::transmute(
    
    `Threshold strategy` =
      Method,
    
    Threshold =
      round(
        Threshold,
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
    
    Accuracy =
      round(
        Accuracy,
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
      )
  )


readr::write_csv(
  publication_logistic_threshold_table,
  here::here(
    "tables",
    "publication_logistic_threshold_table.csv"
  )
)


# ============================================================
# 16. ALL-MODEL PUBLICATION THRESHOLD TABLE
# ============================================================

publication_all_thresholds <-
  test_threshold_performance %>%
  
  dplyr::transmute(
    
    Model,
    
    `Threshold strategy` =
      Method,
    
    Threshold =
      round(
        Threshold,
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
      )
  )


readr::write_csv(
  publication_all_thresholds,
  here::here(
    "tables",
    "publication_all_model_threshold_performance.csv"
  )
)


# ============================================================
# 17. THRESHOLD CHANGE RELATIVE TO 0.50
# ============================================================
#
# Particularly useful for showing how sensitivity/specificity
# change once OOF-derived thresholds are used.

threshold_change_table <-
  test_threshold_performance %>%
  
  dplyr::select(
    Model,
    Method,
    Threshold,
    Sensitivity,
    Specificity,
    PPV,
    NPV,
    F1,
    MCC,
    Balanced_Accuracy
  ) %>%
  
  tidyr::pivot_wider(
    names_from =
      Method,
    
    values_from = c(
      Threshold,
      Sensitivity,
      Specificity,
      PPV,
      NPV,
      F1,
      MCC,
      Balanced_Accuracy
    )
  )


readr::write_csv(
  threshold_change_table,
  here::here(
    "tables",
    "threshold_change_relative_to_fixed_050.csv"
  )
)


# ============================================================
# 18. STACKED CONFUSION-MATRIX COUNTS ACROSS THRESHOLDS
# ============================================================

stacked_confusion_counts <-
  stacked_threshold_table %>%
  
  dplyr::select(
    Method,
    Threshold,
    TP,
    TN,
    FP,
    FN
  )


readr::write_csv(
  stacked_confusion_counts,
  here::here(
    "tables",
    "stacked_confusion_counts_by_threshold.csv"
  )
)


# ============================================================
# 19. SAVE THRESHOLD ARTIFACT
# ============================================================

threshold_artifact <- list(
  
  derivation_dataset =
    "Training OOF predictions only",
  
  derivation_n =
    nrow(
      oof
    ),
  
  independent_test_n =
    nrow(
      test_probs
    ),
  
  threshold_summary =
    threshold_summary,
  
  oof_selected_threshold_performance =
    oof_selected_threshold_performance,
  
  independent_test_threshold_performance =
    test_threshold_performance,
  
  stacked_test_threshold_performance =
    stacked_threshold_table,
  
  threshold_selection_methods =
    c(
      "Fixed 0.50",
      "Youden index",
      "Maximum F1"
    ),
  
  test_set_used_for_threshold_selection =
    FALSE
)


saveRDS(
  threshold_artifact,
  here::here(
    "artifacts",
    "oof_derived_threshold_artifact.rds"
  )
)


# ============================================================
# 20. SAVE STACKED THRESHOLDS SEPARATELY
# ============================================================

stacked_thresholds <-
  threshold_summary %>%
  
  dplyr::filter(
    Model == "Stacked"
  )


saveRDS(
  stacked_thresholds,
  here::here(
    "artifacts",
    "stacked_locked_thresholds.rds"
  )
)


# ============================================================
# 21. SAVE SESSION INFORMATION
# ============================================================

writeLines(
  capture.output(
    sessionInfo()
  ),
  here::here(
    "logs",
    "sessionInfo_script08.txt"
  )
)


# ============================================================
# 22. HUMAN-READABLE REPORT
# ============================================================

report_path <- here::here(
  "logs",
  "oof_threshold_optimization_report.txt"
)

sink(
  report_path
)

cat(
  "OOF-DERIVED THRESHOLD OPTIMIZATION REPORT\n"
)

cat(
  "=========================================\n\n"
)

cat(
  "Threshold derivation dataset:\n",
  "Training OOF predictions only\n\n"
)

cat(
  "Threshold derivation N: ",
  nrow(
    oof
  ),
  "\n",
  sep = ""
)

cat(
  "Independent test N: ",
  nrow(
    test_probs
  ),
  "\n\n",
  sep = ""
)

cat(
  "OOF-derived thresholds:\n"
)

print(
  threshold_summary
)

cat(
  "\nStacked model independent-test performance:\n"
)

print(
  stacked_threshold_table
)

cat(
  "\nLogistic model independent-test performance:\n"
)

print(
  publication_logistic_threshold_table
)

cat(
  "\nIMPORTANT:\n"
)

cat(
  "The independent test set was not used to select ",
  "Youden or maximum-F1 thresholds.\n"
)

cat(
  "Thresholds were derived exclusively from leakage-free ",
  "training OOF predictions and then applied unchanged ",
  "to the independent test cohort.\n"
)

sink()


# ============================================================
# 23. FINAL CONSOLE SUMMARY
# ============================================================

cat(
  "\n============================================\n"
)

cat(
  "SCRIPT 08 COMPLETE\n"
)

cat(
  "============================================\n\n"
)

cat(
  "Threshold derivation participants: ",
  nrow(
    oof
  ),
  "\n",
  sep = ""
)

cat(
  "Independent test participants: ",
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
  "\n\n",
  sep = ""
)

cat(
  "Thresholds derived from test set: NO\n\n"
)

cat(
  "Main outputs:\n",
  "  tables/oof_derived_thresholds.csv\n",
  "  tables/publication_stacked_threshold_table.csv\n",
  "  tables/publication_logistic_threshold_table.csv\n",
  "  tables/publication_all_model_threshold_performance.csv\n",
  "  tables/stacked_confusion_counts_by_threshold.csv\n",
  "  artifacts/oof_derived_threshold_artifact.rds\n",
  "  artifacts/stacked_locked_thresholds.rds\n\n",
  sep = ""
)

cat(
  "Next step:\n",
  "Review the locked-threshold results before proceeding ",
  "to figures/calibration and sensitivity analyses.\n"
)